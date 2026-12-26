#!/usr/bin/env python3
"""KernelWeave 共享前端 IR 构建器（零框架依赖：仅依赖标准库与 NumPy）。"""

from dataclasses import dataclass
import pathlib
import re
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np


SUPPORTED_KW_DTYPES = ("f32", "f16")
KW_TO_NP_DTYPE = {
	"f32": np.dtype("<f4"),
	"f16": np.dtype("<f2"),
}


@dataclass(frozen=True)
class KwValue:
	"""表示一条已发射的 KernelWeave IR SSA 值及其静态类型元数据。"""

	ssa: str
	shape: Tuple[int, ...]
	dtype: str


def sanitize_symbol(raw_name: str, prefix: str) -> str:
	"""把前端节点或权重名清洗为合法的 MLIR 裸符号名（字母开头）。"""
	cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw_name)
	return f"{prefix}_{cleaned}"


def format_tensor_type(shape: Sequence[int], dtype: str) -> str:
	dims = "x".join(str(int(d)) for d in shape)
	return f"tensor<{dims}x{dtype}>"


def validate_static_shape_dtype(
	shape: Sequence[int],
	kw_dtype: str,
	ctx: str,
	frontend_tag: str = "kw_builder",
) -> Tuple[Tuple[int, ...], str]:
	if kw_dtype not in SUPPORTED_KW_DTYPES:
		raise ValueError(
			f"[{frontend_tag}] Unsupported dtype '{kw_dtype}' at {ctx}; only 'f32' and 'f16' are supported"
		)
	dims = tuple(int(d) for d in shape)
	if len(dims) < 1 or len(dims) > 4:
		raise ValueError(
			f"[{frontend_tag}] Unsupported rank {len(dims)} at {ctx}; KwTensorDesc ABI requires 1 <= rank <= 4"
		)
	for d in dims:
		if d <= 0:
			raise ValueError(f"[{frontend_tag}] Non-positive or dynamic dimension in shape {list(dims)} at {ctx}")
	return dims, kw_dtype


def save_array_bin(arr: np.ndarray, path: pathlib.Path, target_kw_dtype: str) -> None:
	"""将权重转为连续小端 FP32/FP16 后按原始字节落盘，供 kwc.py 直接打包。"""
	if target_kw_dtype not in KW_TO_NP_DTYPE:
		raise ValueError(f"[kw_builder] Unsupported target dtype '{target_kw_dtype}' for {path}")
	np_dt = KW_TO_NP_DTYPE[target_kw_dtype]
	contig = np.ascontiguousarray(arr, dtype=np_dt)
	path.write_bytes(contig.view(np.uint8).tobytes())


class KwIRBuilder:
	"""供 FX 与 ONNX 前端共用的静态 kw 方言文本构建器。"""

	def __init__(self, weights_raw_dir: pathlib.Path, frontend_tag: str = "kw_builder") -> None:
		self.weights_raw_dir = pathlib.Path(weights_raw_dir).resolve()
		self.weights_raw_dir.mkdir(parents=True, exist_ok=True)
		self.frontend_tag = frontend_tag

		self._symbols: Dict[Hashable, str] = {}
		self._used_symbols = set()
		self._weight_sources: Dict[str, str] = {}
		self._weight_decls: Dict[str, str] = {}
		# 记录已声明权重的 (shape, dtype, layout)，防止同一符号名被不同语义重复覆盖
		self._weight_meta: Dict[str, Tuple[Tuple[int, ...], str, str]] = {}
		self._input_sig_parts: List[str] = []
		self._body_lines: List[str] = []
		self._return_line: Optional[str] = None
		self._return_types: List[str] = []
		self._ssa_counter = 0

	def next_ssa(self, prefix: str = "v") -> str:
		name = f"%{prefix}{self._ssa_counter}"
		self._ssa_counter += 1
		return name

	def add_input(self, shape: Sequence[int], kw_dtype: str, ctx: str) -> KwValue:
		dims, dt = validate_static_shape_dtype(shape, kw_dtype, ctx, self.frontend_tag)
		ssa = f"%arg{len(self._input_sig_parts)}"
		self._input_sig_parts.append(f"{ssa}: {format_tensor_type(dims, dt)}")
		return KwValue(ssa=ssa, shape=dims, dtype=dt)

	def weight_symbol(self, identity: Hashable, raw_name: str, prefix: str) -> str:
		"""按源参数身份复用符号。碰撞序号仅由首次遇到参数的顺序决定。"""
		if identity in self._symbols:
			return self._symbols[identity]
		base = sanitize_symbol(raw_name, prefix)
		sym = base
		suffix = 1
		while sym in self._used_symbols:
			sym = f"{base}_{suffix}"
			suffix += 1
		self._symbols[identity] = sym
		self._used_symbols.add(sym)
		return sym

	def declare_weight(
		self,
		sym: str,
		arr: np.ndarray,
		target_kw_dtype: str,
		layout: str,
	) -> Tuple[Tuple[int, ...], str]:
		dims, dt = validate_static_shape_dtype(arr.shape, target_kw_dtype, f"weight @{sym}", self.frontend_tag)
		meta = (dims, dt, layout)
		if sym in self._weight_meta:
			prev = self._weight_meta[sym]
			if prev[:2] == meta[:2] and prev[2] != layout:
				raise NotImplementedError(
					f"[{self.frontend_tag}] Shared weight @{sym} with multiple layouts "
					f"({prev[2]}, {layout}) is unsupported"
				)
			if prev != meta:
				raise ValueError(
					f"[{self.frontend_tag}] Conflicting re-declaration for weight @{sym}: "
					f"existing={self._weight_meta[sym]}, new={meta}"
				)
			# 同一声明再次出现时核对实际导出字节，防止同形不同值的权重被静默复用。
			path = self.weights_raw_dir / f"{self._weight_sources[sym]}.bin"
			if path.read_bytes() != np.ascontiguousarray(arr, dtype=KW_TO_NP_DTYPE[dt]).tobytes():
				raise ValueError(f"[{self.frontend_tag}] Conflicting weight contents for @{sym}")
			return dims, dt

		# MLIR 符号区分大小写，挂载的 Windows 目录可能不区分。物理文件独立编号。
		source = f"weight_{len(self._weight_decls):04d}"
		save_array_bin(arr, self.weights_raw_dir / f"{source}.bin", dt)
		self._weight_sources[sym] = source
		ty_str = format_tensor_type(dims, dt)
		self._weight_decls[sym] = (
			f'\tkw.weight @{sym} : {ty_str} {{layout = "{layout}", source = "{source}", transform = "none"}}'
		)
		self._weight_meta[sym] = meta
		return dims, dt

	def emit_get_weight(
		self,
		sym: str,
		shape: Sequence[int],
		kw_dtype: str,
		ssa_prefix: str = "w",
	) -> KwValue:
		dims, dt = validate_static_shape_dtype(shape, kw_dtype, f"get_weight @{sym}", self.frontend_tag)
		if sym not in self._weight_meta or self._weight_meta[sym][:2] != (dims, dt):
			raise ValueError(f"[{self.frontend_tag}] Missing or incompatible declaration for @{sym}")
		ssa = self.next_ssa(ssa_prefix)
		ty_str = format_tensor_type(dims, dt)
		self._body_lines.append(f"\t\t{ssa} = kw.get_weight @{sym} : {ty_str}")
		return KwValue(ssa=ssa, shape=dims, dtype=dt)

	def emit_cast_if_needed(self, val: KwValue, target_dtype: str) -> KwValue:
		if val.dtype == target_dtype:
			return val
		validate_static_shape_dtype(val.shape, target_dtype, "cast target", self.frontend_tag)
		dst = self.next_ssa("cast")
		src_ty = format_tensor_type(val.shape, val.dtype)
		dst_ty = format_tensor_type(val.shape, target_dtype)
		self._body_lines.append(f"\t\t{dst} = kw.cast {val.ssa} : {src_ty} -> {dst_ty}")
		return KwValue(ssa=dst, shape=val.shape, dtype=target_dtype)

	def emit_explicit_cast(self, val: KwValue, declared_dtype: str, target_dtype: str) -> KwValue:
		"""只在显式转换的消费边恢复源图精度，保留其他分支的 FP32 中间值。"""
		source = self.emit_cast_if_needed(val, declared_dtype)
		return self.emit_cast_if_needed(source, target_dtype)

	def emit_matmul(
		self,
		lhs: KwValue,
		rhs: KwValue,
		transpose_b: bool,
		ctx: str = "matmul",
	) -> KwValue:
		if len(lhs.shape) != 2 or len(rhs.shape) != 2:
			raise ValueError(
				f"[{self.frontend_tag}] {ctx} requires 2D operands, got lhs={list(lhs.shape)}, rhs={list(rhs.shape)}"
			)
		if lhs.dtype != rhs.dtype:
			raise ValueError(
				f"[{self.frontend_tag}] {ctx} dtype mismatch: lhs={lhs.dtype}, rhs={rhs.dtype}"
			)
		m_dim, k_dim = lhs.shape
		if transpose_b:
			n_dim, rhs_k = rhs.shape
		else:
			rhs_k, n_dim = rhs.shape
		if rhs_k != k_dim:
			raise ValueError(
				f"[{self.frontend_tag}] {ctx} K mismatch: lhs K={k_dim}, rhs K={rhs_k} (transpose_b={transpose_b})"
			)

		out_shape = (m_dim, n_dim)
		mm_ssa = self.next_ssa("mm")
		lhs_ty = format_tensor_type(lhs.shape, lhs.dtype)
		rhs_ty = format_tensor_type(rhs.shape, rhs.dtype)
		# KernelWeave 约定 GEMM 累加与输出统一在 FP32 域完成。
		out_ty = format_tensor_type(out_shape, "f32")
		tb_str = "true" if transpose_b else "false"
		self._body_lines.append(
			f"\t\t{mm_ssa} = kw.matmul {lhs.ssa}, {rhs.ssa} {{transpose_b = {tb_str}}} : "
			f"({lhs_ty}, {rhs_ty}) -> {out_ty}"
		)
		return KwValue(ssa=mm_ssa, shape=out_shape, dtype="f32")

	def emit_bias_add(self, x: KwValue, bias: KwValue, ctx: str = "bias_add") -> KwValue:
		if len(x.shape) != 2 or len(bias.shape) != 1:
			raise ValueError(
				f"[{self.frontend_tag}] {ctx} expects 2D input and 1D bias, got x={list(x.shape)}, bias={list(bias.shape)}"
			)
		if x.shape[1] != bias.shape[0]:
			raise ValueError(
				f"[{self.frontend_tag}] {ctx} N mismatch: x N={x.shape[1]}, bias N={bias.shape[0]}"
			)
		x_f32 = self.emit_cast_if_needed(x, "f32")
		b_f32 = self.emit_cast_if_needed(bias, "f32")
		ba_ssa = self.next_ssa("bias")
		x_ty = format_tensor_type(x_f32.shape, "f32")
		b_ty = format_tensor_type(b_f32.shape, "f32")
		self._body_lines.append(f"\t\t{ba_ssa} = kw.bias_add {x_f32.ssa}, {b_f32.ssa} : ({x_ty}, {b_ty}) -> {x_ty}")
		return KwValue(ssa=ba_ssa, shape=x_f32.shape, dtype="f32")

	def emit_linear(
		self,
		x: KwValue,
		w_sym: str,
		w_arr: np.ndarray,
		w_dtype: str,
		w_layout: str,
		b_sym: Optional[str] = None,
		b_arr: Optional[np.ndarray] = None,
		ctx: str = "linear",
	) -> KwValue:
		if len(x.shape) != 2:
			raise ValueError(f"[{self.frontend_tag}] Linear '{ctx}' requires 2D input [M, K], got {list(x.shape)}")
		if w_layout not in ("NK", "KN"):
			raise ValueError(f"[{self.frontend_tag}] Linear '{ctx}' expects layout 'NK' or 'KN', got '{w_layout}'")

		w_shape, w_dt = self.declare_weight(w_sym, w_arr, w_dtype, w_layout)
		# 自动把输入对齐到权重精度（例如两层 FP16 MLP 中间自动插入 f32 -> f16 的 kw.cast）。
		x_aligned = self.emit_cast_if_needed(x, w_dt)
		w_val = self.emit_get_weight(w_sym, w_shape, w_dt, ssa_prefix="w")
		transpose_b = (w_layout == "NK")
		cur = self.emit_matmul(x_aligned, w_val, transpose_b=transpose_b, ctx=f"Linear '{ctx}'")

		if b_arr is not None:
			if b_sym is None:
				raise ValueError(f"[{self.frontend_tag}] Linear '{ctx}' has bias array without symbol name")
			# V2 精度约定：Bias 统一以 FP32 落盘并与 FP32 GEMM 输出相加。
			b_shape, _ = self.declare_weight(b_sym, b_arr, "f32", "1D")
			b_val = self.emit_get_weight(b_sym, b_shape, "f32", ssa_prefix="b")
			cur = self.emit_bias_add(cur, b_val, ctx=f"Linear bias '{ctx}'")
		return cur

	def emit_relu(self, x: KwValue) -> KwValue:
		# CUDA Runtime 当前仅实现 FP32 ReLU，上游为 FP16 时显式升精度到 FP32。
		x_f32 = self.emit_cast_if_needed(x, "f32")
		out_ssa = self.next_ssa("relu")
		ty_str = format_tensor_type(x_f32.shape, "f32")
		self._body_lines.append(f"\t\t{out_ssa} = kw.relu {x_f32.ssa} : {ty_str} -> {ty_str}")
		return KwValue(ssa=out_ssa, shape=x_f32.shape, dtype="f32")

	def emit_silu(self, x: KwValue) -> KwValue:
		# CUDA Runtime 当前仅实现 FP32 SiLU，上游为 FP16 时显式升精度到 FP32。
		x_f32 = self.emit_cast_if_needed(x, "f32")
		out_ssa = self.next_ssa("silu")
		ty_str = format_tensor_type(x_f32.shape, "f32")
		self._body_lines.append(f"\t\t{out_ssa} = kw.silu {x_f32.ssa} : {ty_str} -> {ty_str}")
		return KwValue(ssa=out_ssa, shape=x_f32.shape, dtype="f32")

	def emit_binary_elemwise(self, lhs: KwValue, rhs: KwValue, op_name: str, ctx: str) -> KwValue:
		if op_name not in ("mul", "add"):
			raise ValueError(f"[{self.frontend_tag}] Unsupported binary elemwise op '{op_name}' at {ctx}")
		if lhs.shape != rhs.shape:
			raise ValueError(
				f"[{self.frontend_tag}] {ctx} does not support broadcasting: lhs={list(lhs.shape)}, rhs={list(rhs.shape)}"
			)
		# kw.mul 与 kw.add 约定在 FP32 域执行；FP16 残差输入在此自动插入 f16 -> f32 的 kw.cast。
		lhs_f32 = self.emit_cast_if_needed(lhs, "f32")
		rhs_f32 = self.emit_cast_if_needed(rhs, "f32")
		out_ssa = self.next_ssa(op_name)
		ty_str = format_tensor_type(lhs_f32.shape, "f32")
		self._body_lines.append(f"\t\t{out_ssa} = kw.{op_name} {lhs_f32.ssa}, {rhs_f32.ssa} : ({ty_str}, {ty_str}) -> {ty_str}")
		return KwValue(ssa=out_ssa, shape=lhs_f32.shape, dtype="f32")

	def emit_softmax(
		self,
		x: KwValue,
		dim: Optional[int],
		target_dtype: Optional[str],
		ctx: str,
	) -> KwValue:
		if len(x.shape) != 2:
			raise ValueError(f"[{self.frontend_tag}] {ctx} only supports 2D tensors, got shape {list(x.shape)}")
		# 仅支持沿最后一维（2D 张量下 dim=-1 或 dim=1）做行 Softmax，拒绝未指定或 dim=0。
		if dim not in (-1, 1):
			raise ValueError(f"[{self.frontend_tag}] {ctx} only supports last-dim (dim=-1 or 1), got dim={dim}")
		cur = x
		if target_dtype is not None:
			_, dst_dt = validate_static_shape_dtype(x.shape, target_dtype, ctx, self.frontend_tag)
			cur = self.emit_cast_if_needed(cur, dst_dt)
		out_ssa = self.next_ssa("softmax")
		ty_str = format_tensor_type(cur.shape, cur.dtype)
		self._body_lines.append(f"\t\t{out_ssa} = kw.softmax {cur.ssa} : {ty_str} -> {ty_str}")
		return KwValue(ssa=out_ssa, shape=cur.shape, dtype=cur.dtype)

	def emit_reshape(self, x: KwValue, target_shape: Sequence[int], ctx: str = "reshape") -> KwValue:
		dims, dt = validate_static_shape_dtype(target_shape, x.dtype, ctx, self.frontend_tag)
		src_elems = 1
		for d in x.shape:
			src_elems *= d
		dst_elems = 1
		for d in dims:
			dst_elems *= d
		if src_elems != dst_elems:
			raise ValueError(
				f"[{self.frontend_tag}] {ctx} element count mismatch: "
				f"{list(x.shape)} ({src_elems}) -> {list(dims)} ({dst_elems})"
			)
		if dims == x.shape:
			return x
		out_ssa = self.next_ssa("reshape")
		src_ty = format_tensor_type(x.shape, dt)
		dst_ty = format_tensor_type(dims, dt)
		self._body_lines.append(f"\t\t{out_ssa} = kw.reshape {x.ssa} : {src_ty} -> {dst_ty}")
		return KwValue(ssa=out_ssa, shape=dims, dtype=dt)

	def emit_transpose(self, x: KwValue, perm: Sequence[int], ctx: str = "transpose") -> KwValue:
		rank = len(x.shape)
		if rank < 2 or rank > 4:
			raise ValueError(f"[{self.frontend_tag}] {ctx} requires 2D-4D input, got {list(x.shape)}")
		perm_t = tuple(int(p) for p in perm)
		if len(perm_t) != rank or sorted(perm_t) != list(range(rank)):
			raise ValueError(f"[{self.frontend_tag}] {ctx} invalid permutation {list(perm_t)} for rank {rank}")
		if perm_t == tuple(range(rank)):
			return x
		out_shape = tuple(x.shape[p] for p in perm_t)
		out_ssa = self.next_ssa("transpose")
		src_ty = format_tensor_type(x.shape, x.dtype)
		dst_ty = format_tensor_type(out_shape, x.dtype)
		if rank == 2 and perm_t == (1, 0):
			self._body_lines.append(f"\t\t{out_ssa} = kw.transpose {x.ssa} : {src_ty} -> {dst_ty}")
		else:
			perm_str = ", ".join(str(p) for p in perm_t)
			self._body_lines.append(
				f"\t\t{out_ssa} = kw.transpose {x.ssa} {{perm = array<i64: {perm_str}>}} : {src_ty} -> {dst_ty}"
			)
		return KwValue(ssa=out_ssa, shape=out_shape, dtype=x.dtype)

	def emit_linear(
		self,
		x: KwValue,
		w_sym: str,
		w_arr: np.ndarray,
		w_dtype: str,
		w_layout: str,
		b_sym: Optional[str] = None,
		b_arr: Optional[np.ndarray] = None,
		ctx: str = "linear",
		output_dtype: Optional[str] = None,
	) -> KwValue:
		if len(x.shape) < 2 or len(x.shape) > 4:
			raise ValueError(f"[{self.frontend_tag}] Linear '{ctx}' requires 2D-4D input, got {list(x.shape)}")
		if w_layout not in ("NK", "KN"):
			raise ValueError(f"[{self.frontend_tag}] Linear '{ctx}' expects layout 'NK' or 'KN', got '{w_layout}'")

		lead_shape = x.shape[:-1]
		x_2d = x
		if len(x.shape) > 2:
			flat_m = 1
			for d in lead_shape:
				flat_m *= d
			# 多维连续 Linear 折叠前导维到 2D，直接复用 V2/V3 预打包、成本模型与 WMMA 核。
			x_2d = self.emit_reshape(x, (flat_m, x.shape[-1]), ctx=f"Linear '{ctx}' flatten")

		w_shape, w_dt = self.declare_weight(w_sym, w_arr, w_dtype, w_layout)
		x_aligned = self.emit_cast_if_needed(x_2d, w_dt)
		w_val = self.emit_get_weight(w_sym, w_shape, w_dt, ssa_prefix="w")
		transpose_b = (w_layout == "NK")
		cur = self.emit_matmul(x_aligned, w_val, transpose_b=transpose_b, ctx=f"Linear '{ctx}'")

		if b_arr is not None:
			if b_sym is None:
				raise ValueError(f"[{self.frontend_tag}] Linear '{ctx}' has bias array without symbol name")
			b_shape, _ = self.declare_weight(b_sym, b_arr, "f32", "1D")
			b_val = self.emit_get_weight(b_sym, b_shape, "f32", ssa_prefix="b")
			cur = self.emit_bias_add(cur, b_val, ctx=f"Linear bias '{ctx}'")

		if output_dtype is not None:
			validate_static_shape_dtype(cur.shape, output_dtype, f"Linear '{ctx}' output", self.frontend_tag)
			cur = self.emit_cast_if_needed(cur, output_dtype)

		if len(x.shape) > 2:
			cur = self.emit_reshape(cur, lead_shape + (cur.shape[-1],), ctx=f"Linear '{ctx}' unflatten")
		return cur

	def emit_silu(self, x: KwValue, target_dtype: str = "f32") -> KwValue:
		_, dst_dt = validate_static_shape_dtype(x.shape, target_dtype, "silu", self.frontend_tag)
		x_aligned = self.emit_cast_if_needed(x, dst_dt)
		out_ssa = self.next_ssa("silu")
		ty_str = format_tensor_type(x_aligned.shape, dst_dt)
		self._body_lines.append(f"\t\t{out_ssa} = kw.silu {x_aligned.ssa} : {ty_str} -> {ty_str}")
		return KwValue(ssa=out_ssa, shape=x_aligned.shape, dtype=dst_dt)

	def emit_binary_elemwise(
		self,
		lhs: KwValue,
		rhs: KwValue,
		op_name: str,
		ctx: str,
		target_dtype: str = "f32",
	) -> KwValue:
		if op_name not in ("mul", "add"):
			raise ValueError(f"[{self.frontend_tag}] Unsupported binary elemwise op '{op_name}' at {ctx}")
		if lhs.shape != rhs.shape:
			raise ValueError(
				f"[{self.frontend_tag}] {ctx} does not support broadcasting: lhs={list(lhs.shape)}, rhs={list(rhs.shape)}"
			)
		_, dst_dt = validate_static_shape_dtype(lhs.shape, target_dtype, ctx, self.frontend_tag)
		lhs_aligned = self.emit_cast_if_needed(lhs, dst_dt)
		rhs_aligned = self.emit_cast_if_needed(rhs, dst_dt)
		out_ssa = self.next_ssa(op_name)
		ty_str = format_tensor_type(lhs_aligned.shape, dst_dt)
		self._body_lines.append(
			f"\t\t{out_ssa} = kw.{op_name} {lhs_aligned.ssa}, {rhs_aligned.ssa} : ({ty_str}, {ty_str}) -> {ty_str}"
		)
		return KwValue(ssa=out_ssa, shape=lhs_aligned.shape, dtype=dst_dt)

	def set_outputs(self, values: Sequence[KwValue], output_dtype: Optional[str] = None) -> None:
		if output_dtype is not None and output_dtype not in SUPPORTED_KW_DTYPES:
			raise ValueError(
				f"[{self.frontend_tag}] Invalid output_dtype '{output_dtype}', expected 'f32', 'f16', or None"
			)
		if not values:
			raise ValueError(f"[{self.frontend_tag}] Model must produce at least one output")

		ret_ssas: List[str] = []
		ret_types: List[str] = []
		for v in values:
			cur = self.emit_cast_if_needed(v, output_dtype) if output_dtype is not None else v
			ret_ssas.append(cur.ssa)
			ret_types.append(format_tensor_type(cur.shape, cur.dtype))
		self._return_types = ret_types
		self._return_line = f"\t\treturn {', '.join(ret_ssas)} : {', '.join(ret_types)}"

	def build_mlir_text(self) -> str:
		if self._return_line is None:
			raise RuntimeError(f"[{self.frontend_tag}] Graph has no output node")
		ret_sig = self._return_types[0] if len(self._return_types) == 1 else f"({', '.join(self._return_types)})"
		lines: List[str] = ["module {"]
		for decl in self._weight_decls.values():
			lines.append(decl)
		if self._weight_decls:
			lines.append("")
		lines.append(f"\tfunc.func @forward({', '.join(self._input_sig_parts)}) -> {ret_sig} {{")
		lines.extend(self._body_lines)
		lines.append(self._return_line)
		lines.append("\t}")
		lines.append("}")
		return "\n".join(lines) + "\n"

	def write_mlir(self, mlir_path: pathlib.Path) -> pathlib.Path:
		out_p = pathlib.Path(mlir_path).resolve()
		out_p.parent.mkdir(parents=True, exist_ok=True)
		out_p.write_text(self.build_mlir_text(), encoding="utf-8")
		return out_p

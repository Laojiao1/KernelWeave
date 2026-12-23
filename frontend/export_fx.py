#!/usr/bin/env python3
"""KernelWeave 轻量 torch.fx 前端：将静态 PyTorch nn.Module 导出为 kw .mlir 与 weights_raw/*.bin。"""

import pathlib
import operator
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.passes.shape_prop import ShapeProp


TORCH_TO_KW_DTYPE = {
	torch.float32: "f32",
	torch.float16: "f16",
}


def sanitize_symbol(raw_name: str, prefix: str) -> str:
	"""把 PyTorch 模块名（如 '0'、'layers.0.fc'）清洗为合法的 MLIR 裸符号名（字母开头）。"""
	cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw_name)
	return f"{prefix}_{cleaned}"


def format_tensor_type(shape: Sequence[int], dtype: str) -> str:
	dims = "x".join(str(int(d)) for d in shape)
	return f"tensor<{dims}x{dtype}>"


def validate_static_tensor_meta(shape: Sequence[int], dtype: torch.dtype, ctx: str) -> Tuple[List[int], str]:
	if dtype not in TORCH_TO_KW_DTYPE:
		raise ValueError(
			f"[export_fx] Unsupported dtype {dtype} at {ctx}; only torch.float32 and torch.float16 are supported"
		)
	dims = [int(d) for d in shape]
	if len(dims) < 1 or len(dims) > 4:
		raise ValueError(
			f"[export_fx] Unsupported rank {len(dims)} at {ctx}; KwTensorDesc ABI requires 1 <= rank <= 4"
		)
	for d in dims:
		if d <= 0:
			raise ValueError(f"[export_fx] Non-positive or dynamic dimension in shape {dims} at {ctx}")
	return dims, TORCH_TO_KW_DTYPE[dtype]


def save_tensor_bin(tensor: torch.Tensor, path: pathlib.Path, target_dtype: torch.dtype) -> None:
	"""将权重转为目标精度与连续内存后按裸字节落盘，统一兼容 FP32 与 FP16。"""
	t = tensor.detach().to(dtype=target_dtype).contiguous().cpu()
	# 按 uint8 视图取字节，避开不同 NumPy 版本对 float16 字节序的细微差异。
	raw = t.view(torch.uint8).numpy().tobytes()
	path.write_bytes(raw)


def _resolve_attr(root: nn.Module, target: str) -> Any:
	"""沿点号路径从根模块逐级取出 get_attr 引用的参数或 Buffer。"""
	obj: Any = root
	for atom in target.split("."):
		if not hasattr(obj, atom):
			raise AttributeError(f"[export_fx] Missing attribute '{atom}' while resolving '{target}'")
		obj = getattr(obj, atom)
	return obj


def _extract_to_dtype(node: torch.fx.Node) -> Optional[torch.dtype]:
	"""从 tensor.to(...) 的位置参数或关键字参数中解析目标 dtype（若仅切 device 则返回 None）。"""
	if "dtype" in node.kwargs and node.kwargs["dtype"] is not None:
		return node.kwargs["dtype"]
	for arg in node.args[1:]:
		if isinstance(arg, torch.dtype):
			return arg
	return None

def _extract_softmax_args(node: torch.fx.Node) -> Tuple[Optional[int], Optional[torch.dtype]]:
	"""从 F.softmax / torch.softmax / tensor.softmax 节点解析 dim 与可选 dtype 参数。"""
	dim = node.kwargs.get("dim", None)
	if dim is None and len(node.args) >= 2:
		dim = node.args[1]
	dtype = node.kwargs.get("dtype", None)
	return dim, dtype

def export_fx_to_kw(
	model: nn.Module,
	example_inputs: Union[torch.Tensor, Sequence[torch.Tensor]],
	out_dir: Union[str, pathlib.Path],
	output_dtype: Optional[str] = None,
) -> Tuple[pathlib.Path, pathlib.Path]:
	"""将 PyTorch nn.Module 静态图导出为 <out_dir>/model.mlir 与 <out_dir>/weights_raw/*.bin。

	精度语义严格对齐 KernelWeave V2：
	- nn.Linear 权重保持原 FP16/FP32 精度；若输入 IR 精度与权重不匹配，自动插入显式 kw.cast；
	- kw.matmul 输出、kw.bias_add 与 kw.relu 统一在 FP32 域执行（Bias 自动以 FP32 落盘）；
	- 最终输出默认保留自然 IR 精度（即 Linear/Bias/ReLU 后的 FP32），传入 output_dtype='f16' 时自动补尾 cast。
	"""
	if output_dtype is not None and output_dtype not in ("f32", "f16"):
		raise ValueError(f"[export_fx] Invalid output_dtype '{output_dtype}', expected 'f32', 'f16', or None")

	if isinstance(example_inputs, torch.Tensor):
		inputs_tuple = (example_inputs,)
	else:
		inputs_tuple = tuple(example_inputs)
	if not inputs_tuple:
		raise ValueError("[export_fx] example_inputs must contain at least one tensor")

	out_path = pathlib.Path(out_dir).resolve()
	weights_raw_dir = out_path / "weights_raw"
	weights_raw_dir.mkdir(parents=True, exist_ok=True)

	model.eval()
	with torch.no_grad():
		gm = torch.fx.symbolic_trace(model)
		# 利用 ShapeProp 在真实样例输入上跑一遍元数据前向，获取每个 FX 节点的精确静态 shape。
		ShapeProp(gm).propagate(*inputs_tuple)

	named_modules = dict(gm.named_modules())

	# 顶层 kw.weight 声明表（按符号名去重，支持共享权重模块被多次调用）
	weight_decls: Dict[str, str] = {}
	body_lines: List[str] = []
	input_sig_parts: List[str] = []
	return_line: Optional[str] = None
	return_types: List[str] = []

	# 记录每个 FX 节点在 KernelWeave IR 中的 SSA 变量名、静态形状与当前真实 IR 精度。
	val_ssa: Dict[torch.fx.Node, str] = {}
	val_shape: Dict[torch.fx.Node, List[int]] = {}
	val_dtype: Dict[torch.fx.Node, str] = {}
	# 记录 get_attr 节点对应的 (符号名, 原始张量)，供裸 nn.Linear / F.linear 复用。
	attr_tensors: Dict[torch.fx.Node, Tuple[str, torch.Tensor]] = {}

	ssa_counter = 0

	def next_ssa(prefix: str = "v") -> str:
		nonlocal ssa_counter
		name = f"%{prefix}{ssa_counter}"
		ssa_counter += 1
		return name

	def emit_cast_if_needed(ssa: str, shape: List[int], cur_dtype: str, target_dtype: str) -> Tuple[str, str]:
		if cur_dtype == target_dtype:
			return ssa, cur_dtype
		dst = next_ssa("cast")
		src_ty = format_tensor_type(shape, cur_dtype)
		dst_ty = format_tensor_type(shape, target_dtype)
		body_lines.append(f"\t\t{dst} = kw.cast {ssa} : {src_ty} -> {dst_ty}")
		return dst, target_dtype

	def declare_weight(sym: str, tensor: torch.Tensor, target_torch_dtype: torch.dtype, layout: str) -> Tuple[List[int], str]:
		shape, kw_dt = validate_static_tensor_meta(tensor.shape, target_torch_dtype, f"weight @{sym}")
		if sym not in weight_decls:
			save_tensor_bin(tensor, weights_raw_dir / f"{sym}.bin", target_torch_dtype)
			ty_str = format_tensor_type(shape, kw_dt)
			weight_decls[sym] = (
				f'\tkw.weight @{sym} : {ty_str} {{layout = "{layout}", source = "{sym}", transform = "none"}}'
			)
		return shape, kw_dt

	def emit_linear(
		node: torch.fx.Node,
		in_node: torch.fx.Node,
		w_sym: str,
		w_tensor: torch.Tensor,
		b_sym: Optional[str],
		b_tensor: Optional[torch.Tensor],
		ctx: str,
	) -> None:
		in_shape = val_shape[in_node]
		if len(in_shape) != 2:
			raise ValueError(f"[export_fx] Linear '{ctx}' requires 2D input [M, K], got {in_shape}")
		m_dim, k_dim = in_shape[0], in_shape[1]
		n_dim, w_k = int(w_tensor.shape[0]), int(w_tensor.shape[1])
		if w_k != k_dim:
			raise ValueError(f"[export_fx] Linear '{ctx}' K mismatch: input K={k_dim}, weight K={w_k}")

		w_shape, w_dt = declare_weight(w_sym, w_tensor, w_tensor.dtype, "NK")

		# 自动对齐输入精度到权重精度（例如两层 FP16 MLP 中间自动插入 f32 -> f16 的 kw.cast）。
		x_ssa, x_dt = emit_cast_if_needed(val_ssa[in_node], in_shape, val_dtype[in_node], w_dt)

		w_ssa = next_ssa("w")
		w_ty = format_tensor_type(w_shape, w_dt)
		body_lines.append(f"\t\t{w_ssa} = kw.get_weight @{w_sym} : {w_ty}")

		out_shape = [m_dim, n_dim]
		mm_ssa = next_ssa("mm")
		x_ty = format_tensor_type(in_shape, x_dt)
		out_f32_ty = format_tensor_type(out_shape, "f32")
		body_lines.append(
			f"\t\t{mm_ssa} = kw.matmul {x_ssa}, {w_ssa} {{transpose_b = true}} : "
			f"({x_ty}, {w_ty}) -> {out_f32_ty}"
		)
		cur_ssa = mm_ssa

		if b_tensor is not None:
			assert b_sym is not None
			# V2 精度约定：Bias 统一以 FP32 落盘并与 FP32 GEMM 输出相加。
			b_shape, _ = declare_weight(b_sym, b_tensor, torch.float32, "1D")
			b_ty = format_tensor_type(b_shape, "f32")
			b_ssa = next_ssa("b")
			body_lines.append(f"\t\t{b_ssa} = kw.get_weight @{b_sym} : {b_ty}")

			ba_ssa = next_ssa("bias")
			body_lines.append(
				f"\t\t{ba_ssa} = kw.bias_add {cur_ssa}, {b_ssa} : "
				f"({out_f32_ty}, {b_ty}) -> {out_f32_ty}"
			)
			cur_ssa = ba_ssa

		val_ssa[node] = cur_ssa
		val_shape[node] = out_shape
		val_dtype[node] = "f32"

	def emit_relu(node: torch.fx.Node, in_node: torch.fx.Node) -> None:
		in_ssa = val_ssa[in_node]
		shape = list(val_shape[in_node])
		in_dt = val_dtype[in_node]
		# CUDA Runtime 当前仅实现 FP32 ReLU，若直接对 FP16 输入做 ReLU 则显式升精度到 FP32。
		in_ssa, in_dt = emit_cast_if_needed(in_ssa, shape, in_dt, "f32")
		out_ssa = next_ssa("relu")
		ty_str = format_tensor_type(shape, "f32")
		body_lines.append(f"\t\t{out_ssa} = kw.relu {in_ssa} : {ty_str} -> {ty_str}")
		val_ssa[node] = out_ssa
		val_shape[node] = shape
		val_dtype[node] = "f32"

	def emit_silu(node: torch.fx.Node, in_node: torch.fx.Node) -> None:
		in_ssa = val_ssa[in_node]
		shape = list(val_shape[in_node])
		in_dt = val_dtype[in_node]
		# CUDA Runtime 当前仅实现 FP32 SiLU，若上游为 FP16 则显式升精度到 FP32。
		in_ssa, in_dt = emit_cast_if_needed(in_ssa, shape, in_dt, "f32")
		out_ssa = next_ssa("silu")
		ty_str = format_tensor_type(shape, "f32")
		body_lines.append(f"\t\t{out_ssa} = kw.silu {in_ssa} : {ty_str} -> {ty_str}")
		val_ssa[node] = out_ssa
		val_shape[node] = shape
		val_dtype[node] = "f32"

	def emit_binary_elemwise(
		node: torch.fx.Node,
		lhs_arg: Any,
		rhs_arg: Any,
		op_name: str,
		ctx: str,
	) -> None:
		if not isinstance(lhs_arg, torch.fx.Node) or not isinstance(rhs_arg, torch.fx.Node):
			raise ValueError(f"[export_fx] {ctx} requires two Tensor operands (scalar ops are unsupported)")
		lhs_shape = list(val_shape[lhs_arg])
		rhs_shape = list(val_shape[rhs_arg])
		if lhs_shape != rhs_shape:
			raise ValueError(
				f"[export_fx] {ctx} does not support broadcasting: lhs={lhs_shape}, rhs={rhs_shape}"
			)
		# kw.mul 与 kw.add 约定在 FP32 域执行；FP16 残差输入会在此自动插入 kw.cast f16 -> f32。
		lhs_ssa, _ = emit_cast_if_needed(val_ssa[lhs_arg], lhs_shape, val_dtype[lhs_arg], "f32")
		rhs_ssa, _ = emit_cast_if_needed(val_ssa[rhs_arg], rhs_shape, val_dtype[rhs_arg], "f32")
		out_ssa = next_ssa(op_name)
		ty_str = format_tensor_type(lhs_shape, "f32")
		body_lines.append(f"\t\t{out_ssa} = kw.{op_name} {lhs_ssa}, {rhs_ssa} : ({ty_str}, {ty_str}) -> {ty_str}")
		val_ssa[node] = out_ssa
		val_shape[node] = lhs_shape
		val_dtype[node] = "f32"

	def emit_softmax(
		node: torch.fx.Node,
		in_node: torch.fx.Node,
		dim: Optional[int],
		target_torch_dtype: Optional[torch.dtype],
		ctx: str,
	) -> None:
		shape = list(val_shape[in_node])
		if len(shape) != 2:
			raise ValueError(f"[export_fx] {ctx} only supports 2D tensors, got shape {shape}")
		# 仅支持沿最后一维（2D 张量下 dim=-1 或 dim=1）做行 Softmax，拒绝未显式指定或 dim=0。
		if dim not in (-1, 1):
			raise ValueError(f"[export_fx] {ctx} only supports last-dim (dim=-1 or 1), got dim={dim}")
		in_ssa = val_ssa[in_node]
		cur_dt = val_dtype[in_node]
		if target_torch_dtype is not None:
			_, dst_dt = validate_static_tensor_meta(shape, target_torch_dtype, ctx)
			in_ssa, cur_dt = emit_cast_if_needed(in_ssa, shape, cur_dt, dst_dt)
		out_ssa = next_ssa("softmax")
		ty_str = format_tensor_type(shape, cur_dt)
		body_lines.append(f"\t\t{out_ssa} = kw.softmax {in_ssa} : {ty_str} -> {ty_str}")
		val_ssa[node] = out_ssa
		val_shape[node] = shape
		val_dtype[node] = cur_dt

	arg_idx = 0
	for node in gm.graph.nodes:
		if node.op == "placeholder":
			meta = node.meta.get("tensor_meta")
			if meta is None:
				raise ValueError(f"[export_fx] Missing tensor_meta on input '{node.name}'")
			shape, kw_dt = validate_static_tensor_meta(meta.shape, meta.dtype, f"input '{node.name}'")
			ssa = f"%arg{arg_idx}"
			arg_idx += 1
			input_sig_parts.append(f"{ssa}: {format_tensor_type(shape, kw_dt)}")
			val_ssa[node] = ssa
			val_shape[node] = shape
			val_dtype[node] = kw_dt

		elif node.op == "get_attr":
			# 裸 nn.Linear 或函数式 F.linear 经 symbolic_trace 后会把参数抽成 get_attr 节点。
			raw_attr = _resolve_attr(gm, str(node.target))
			if not isinstance(raw_attr, torch.Tensor):
				raise ValueError(
					f"[export_fx] Unsupported non-Tensor get_attr '{node.target}' ({type(raw_attr).__name__})"
				)
			attr_tensors[node] = (sanitize_symbol(str(node.target), "attr"), raw_attr)

		elif node.op == "call_module":
			submod = named_modules[node.target]
			if isinstance(submod, nn.Linear):
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.Linear '{node.target}' expects exactly 1 tensor input")
				w_sym = sanitize_symbol(str(node.target), "w")
				b_sym = sanitize_symbol(str(node.target), "b") if submod.bias is not None else None
				emit_linear(node, node.args[0], w_sym, submod.weight, b_sym, submod.bias, str(node.target))

			elif isinstance(submod, nn.ReLU):
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.ReLU '{node.target}' expects 1 tensor input")
				emit_relu(node, node.args[0])

			elif isinstance(submod, nn.Identity):
				in_node = node.args[0]
				val_ssa[node] = val_ssa[in_node]
				val_shape[node] = list(val_shape[in_node])
				val_dtype[node] = val_dtype[in_node]

			elif isinstance(submod, nn.SiLU):
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.SiLU '{node.target}' expects 1 tensor input")
				emit_silu(node, node.args[0])

			elif isinstance(submod, nn.Softmax):
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.Softmax '{node.target}' expects 1 tensor input")
				emit_softmax(node, node.args[0], submod.dim, None, f"nn.Softmax '{node.target}'")

			else:
				raise NotImplementedError(
					f"[export_fx] Unsupported nn.Module '{type(submod).__name__}' (target='{node.target}')"
				)

		elif node.op == "call_function":
			if node.target in (F.relu, torch.relu):
				emit_relu(node, node.args[0])

			elif node.target in (F.linear, torch._C._nn.linear):
				if len(node.args) < 2 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] linear op '{node.target}' expects (input, weight[, bias])")
				in_node = node.args[0]
				w_node = node.args[1]
				b_node = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
				if w_node not in attr_tensors:
					raise ValueError(f"[export_fx] linear weight must come from get_attr, got {w_node}")
				w_sym, w_tensor = attr_tensors[w_node]
				b_sym: Optional[str] = None
				b_tensor: Optional[torch.Tensor] = None
				if b_node is not None:
					if b_node not in attr_tensors:
						raise ValueError(f"[export_fx] linear bias must come from get_attr, got {b_node}")
					b_sym, b_tensor = attr_tensors[b_node]
				emit_linear(node, in_node, w_sym, w_tensor, b_sym, b_tensor, str(node.name))

			elif node.target is F.silu:
				if len(node.args) < 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] F.silu '{node.name}' expects 1 tensor input")
				emit_silu(node, node.args[0])

			elif node.target in (operator.mul, torch.mul):
				if len(node.args) < 2:
					raise ValueError(f"[export_fx] mul '{node.name}' expects 2 operands")
				emit_binary_elemwise(node, node.args[0], node.args[1], "mul", f"mul '{node.name}'")

			elif node.target in (operator.add, torch.add):
				if len(node.args) < 2:
					raise ValueError(f"[export_fx] add '{node.name}' expects 2 operands")
				if node.kwargs.get("alpha", 1) != 1:
					raise ValueError(f"[export_fx] add '{node.name}' only supports alpha=1")
				emit_binary_elemwise(node, node.args[0], node.args[1], "add", f"add '{node.name}'")

			elif node.target in (F.softmax, torch.softmax):
				if len(node.args) < 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] softmax '{node.name}' expects 1 tensor input")
				dim, target_dt = _extract_softmax_args(node)
				emit_softmax(node, node.args[0], dim, target_dt, f"softmax '{node.name}'")

			else:
				raise NotImplementedError(f"[export_fx] Unsupported function op: {node.target}")

		elif node.op == "call_method":
			in_node = node.args[0]
			if node.target == "half":
				ssa, dt = emit_cast_if_needed(val_ssa[in_node], val_shape[in_node], val_dtype[in_node], "f16")
				val_ssa[node], val_shape[node], val_dtype[node] = ssa, list(val_shape[in_node]), dt

			elif node.target == "float":
				ssa, dt = emit_cast_if_needed(val_ssa[in_node], val_shape[in_node], val_dtype[in_node], "f32")
				val_ssa[node], val_shape[node], val_dtype[node] = ssa, list(val_shape[in_node]), dt

			elif node.target == "to":
				dst_torch_dt = _extract_to_dtype(node)
				if dst_torch_dt is None:
					val_ssa[node] = val_ssa[in_node]
					val_shape[node] = list(val_shape[in_node])
					val_dtype[node] = val_dtype[in_node]
				else:
					_, dst_kw_dt = validate_static_tensor_meta(
						val_shape[in_node], dst_torch_dt, f"method .to() at '{node.name}'"
					)
					ssa, dt = emit_cast_if_needed(
						val_ssa[in_node], val_shape[in_node], val_dtype[in_node], dst_kw_dt
					)
					val_ssa[node], val_shape[node], val_dtype[node] = ssa, list(val_shape[in_node]), dt
					
			elif node.target in ("relu", "relu_"):
				emit_relu(node, in_node)

			elif node.target == "mul":
				if len(node.args) < 2:
					raise ValueError(f"[export_fx] .mul() at '{node.name}' expects 1 argument")
				emit_binary_elemwise(node, in_node, node.args[1], "mul", f".mul() at '{node.name}'")

			elif node.target == "add":
				if len(node.args) < 2:
					raise ValueError(f"[export_fx] .add() at '{node.name}' expects 1 argument")
				if node.kwargs.get("alpha", 1) != 1:
					raise ValueError(f"[export_fx] .add() at '{node.name}' only supports alpha=1")
				emit_binary_elemwise(node, in_node, node.args[1], "add", f".add() at '{node.name}'")

			elif node.target == "softmax":
				dim, target_dt = _extract_softmax_args(node)
				emit_softmax(node, in_node, dim, target_dt, f".softmax() at '{node.name}'")

			else:
				raise NotImplementedError(f"[export_fx] Unsupported tensor method: .{node.target}()")

		elif node.op == "output":
			raw_out = node.args[0]
			out_nodes = list(raw_out) if isinstance(raw_out, (tuple, list)) else [raw_out]
			ret_ssas: List[str] = []
			for out_n in out_nodes:
				if not isinstance(out_n, torch.fx.Node):
					raise ValueError(f"[export_fx] Unsupported non-Node return value: {out_n}")
				ssa = val_ssa[out_n]
				shape = val_shape[out_n]
				dt = val_dtype[out_n]
				if output_dtype is not None:
					ssa, dt = emit_cast_if_needed(ssa, shape, dt, output_dtype)
				ret_ssas.append(ssa)
				return_types.append(format_tensor_type(shape, dt))
			return_line = f"\t\treturn {', '.join(ret_ssas)} : {', '.join(return_types)}"

		else:
			raise NotImplementedError(f"[export_fx] Unsupported FX node op '{node.op}' (target='{node.target}')")

	if return_line is None:
		raise RuntimeError("[export_fx] Traced FX graph has no output node")

	ret_sig = return_types[0] if len(return_types) == 1 else f"({', '.join(return_types)})"
	lines: List[str] = ["module {"]
	for decl in weight_decls.values():
		lines.append(decl)
	if weight_decls:
		lines.append("")
	lines.append(f"\tfunc.func @forward({', '.join(input_sig_parts)}) -> {ret_sig} {{")
	lines.extend(body_lines)
	lines.append(return_line)
	lines.append("\t}")
	lines.append("}")

	mlir_path = out_path / "model.mlir"
	mlir_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
	return mlir_path, weights_raw_dir


if __name__ == "__main__":
	# 独立命令行冒烟示例：导出一个两层 FP16 MLP 到 build/fx_demo
	demo = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 64)).half()
	demo_x = torch.randn(128, 128, dtype=torch.float16)
	out = pathlib.Path(__file__).resolve().parent.parent / "build" / "fx_demo"
	mlir_p, w_dir = export_fx_to_kw(demo, demo_x, out)
	print(f"[export_fx] Exported {mlir_p} and weights under {w_dir}")
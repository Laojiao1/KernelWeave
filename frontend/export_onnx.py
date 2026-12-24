#!/usr/bin/env python3
"""KernelWeave 受限 ONNX 前端（opset 17）：解析静态 ONNX 计算图并复用 KwIRBuilder 导出 .mlir 与 weights_raw/。"""

import pathlib
import sys
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

# 支持以脚本方式直接运行 python frontend/export_onnx.py。
if __package__ in (None, ""):
	sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from frontend.kw_builder import (  # noqa: E402
	KwIRBuilder,
	KwValue,
)


DEFAULT_TARGET_OPSET = 17
ONNX_TO_KW_DTYPE = {
	TensorProto.FLOAT: "f32",
	TensorProto.FLOAT16: "f16",
}


def _get_attr_map(node: onnx.NodeProto) -> Dict[str, onnx.AttributeProto]:
	return {attr.name: attr for attr in node.attribute}


def _get_int_attr(attrs: Dict[str, onnx.AttributeProto], name: str, default: int) -> int:
	if name not in attrs:
		return default
	return int(attrs[name].i)


def _get_float_attr(attrs: Dict[str, onnx.AttributeProto], name: str, default: float) -> float:
	if name not in attrs:
		return default
	return float(attrs[name].f)


def _get_ints_attr(attrs: Dict[str, onnx.AttributeProto], name: str) -> Optional[List[int]]:
	if name not in attrs:
		return None
	return [int(v) for v in attrs[name].ints]


def _extract_value_info_meta(vi: onnx.ValueInfoProto, ctx: str) -> Tuple[Tuple[int, ...], str]:
	tt = vi.type.tensor_type
	if not tt.HasField("elem_type") or tt.elem_type not in ONNX_TO_KW_DTYPE:
		raise ValueError(
			f"[export_onnx] Unsupported dtype enum {tt.elem_type} at {ctx}; only FP32 and FP16 are supported"
		)
	if not tt.HasField("shape"):
		raise ValueError(f"[export_onnx] Missing static shape at {ctx}")
	dims: List[int] = []
	for d in tt.shape.dim:
		if d.dim_param != "":
			raise ValueError(f"[export_onnx] Dynamic dimension '{d.dim_param}' is unsupported at {ctx}")
		if d.dim_value <= 0:
			raise ValueError(f"[export_onnx] Non-positive or unknown dimension {d.dim_value} at {ctx}")
		dims.append(int(d.dim_value))
	return tuple(dims), ONNX_TO_KW_DTYPE[tt.elem_type]


def _check_opset(model: onnx.ModelProto, target_opset: int) -> None:
	if target_opset != DEFAULT_TARGET_OPSET:
		raise ValueError(f"[export_onnx] Only target_opset={DEFAULT_TARGET_OPSET} is supported, got {target_opset}")
	if not model.opset_import:
		raise ValueError("[export_onnx] ONNX model has no opset_import metadata")
	found_default = False
	for imp in model.opset_import:
		if imp.domain in ("", "ai.onnx"):
			found_default = True
			if int(imp.version) != target_opset:
				raise ValueError(
					f"[export_onnx] Unsupported opset version {imp.version}; expected opset {target_opset}"
				)
		else:
			raise ValueError(
				f"[export_onnx] Unsupported custom opset domain '{imp.domain}' (version={imp.version})"
			)
	if not found_default:
		raise ValueError(f"[export_onnx] Missing default ai.onnx opset {target_opset}")


def export_onnx_to_kw(
	onnx_path: Union[str, pathlib.Path],
	out_dir: Union[str, pathlib.Path],
	output_dtype: Optional[str] = None,
	target_opset: int = DEFAULT_TARGET_OPSET,
) -> Tuple[pathlib.Path, pathlib.Path]:
	"""将静态 ONNX 模型（固定 opset 17）导出为 <out_dir>/model.mlir 与 <out_dir>/weights_raw/*.bin。

	精度语义对齐 KernelWeave V2/V3：
	- Gemm / MatMul 权重保持原 FP16/FP32 精度；若输入 IR 精度与权重不匹配，自动插入显式 kw.cast；
	- Gemm / MatMul 输出与 bias_add / relu / silu / mul / add 统一在 FP32 域执行（Bias 以 FP32 落盘）；
	- 仅将单消费者且无外部输出的 Sigmoid(x) * x 规范化为 kw.silu，独立出现的 Sigmoid 明确报错；
	- 显式 Cast 先恢复源图声明精度再转换；出口默认保留 KW 类型，指定 output_dtype 时补尾 cast。
	"""
	if output_dtype is not None and output_dtype not in ("f32", "f16"):
		raise ValueError(f"[export_onnx] Invalid output_dtype '{output_dtype}', expected 'f32', 'f16', or None")

	src_path = pathlib.Path(onnx_path).resolve()
	if not src_path.is_file():
		raise FileNotFoundError(f"[export_onnx] ONNX file not found: {src_path}")

	model = onnx.load(str(src_path))
	onnx.checker.check_model(model)
	_check_opset(model, target_opset)

	# 启用严格静态类型与形状推导，避免遗漏动态维度或错误类型。
	inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True, data_prop=True)
	graph = inferred.graph

	out_path = pathlib.Path(out_dir).resolve()
	weights_raw_dir = out_path / "weights_raw"
	builder = KwIRBuilder(weights_raw_dir, frontend_tag="export_onnx")

	# 源图类型与 KwValue.dtype 独立。即使 KW 在 FP32 域继续计算，仍能找回显式 Cast 的输入类型。
	declared = {vi.name: vi for group in (graph.input, graph.value_info, graph.output) for vi in group}

	def declared_dtype(name: str) -> str:
		if name not in declared:
			raise ValueError(f"[export_onnx] Missing inferred type for '{name}'")
		return _extract_value_info_meta(declared[name], f"value '{name}'")[1]

	# 1) 提取常量 initializer；仅在被算子真正消费时校验 f16/f32 精度，避免无关元数据误报错。
	const_tensors: Dict[str, Tuple[str, np.ndarray, int]] = {}
	initializer_names: Set[str] = set()
	for init in graph.initializer:
		initializer_names.add(init.name)
		arr = numpy_helper.to_array(init)
		const_tensors[init.name] = (builder.weight_symbol(init.name, init.name, "w"), arr, int(init.data_type))

	# 记录被二维常量 Transpose([1,0]) 折叠后的逻辑别名 -> 原常量 (sym, arr, elem_type)。
	transposed_consts: Dict[str, Tuple[str, np.ndarray, int]] = {}
	val_map: Dict[str, KwValue] = {}

	# 2) 注册真实输入（排除旧版 ONNX 将 initializer 同时列在 graph.input 中的情况）。
	for inp in graph.input:
		if inp.name in initializer_names:
			continue
		dims, kw_dt = _extract_value_info_meta(inp, f"input '{inp.name}'")
		val_map[inp.name] = builder.add_input(dims, kw_dt, f"input '{inp.name}'")

	if not val_map:
		raise ValueError("[export_onnx] ONNX graph has no runtime inputs")

	graph_output_names: Set[str] = {out.name for out in graph.output}
	if not graph_output_names:
		raise ValueError("[export_onnx] ONNX graph has no outputs")

	# 3) 预扫描消费者数量与 Sigmoid(x) * x -> kw.silu 模式。
	producer_map: Dict[str, Tuple[int, onnx.NodeProto]] = {}
	consumer_count: Dict[str, int] = {}
	for idx, node in enumerate(graph.node): # 遍历节点，把输出名和产生它的节点对应起来
		for out_name in node.output:
			if out_name:
				producer_map[out_name] = (idx, node)
		for in_name in node.input:
			if in_name:
				consumer_count[in_name] = consumer_count.get(in_name, 0) + 1
	for out_name in graph_output_names:
		consumer_count[out_name] = consumer_count.get(out_name, 0) + 1

	# silu_mul_map: Mul 节点下标 -> x 张量名；absorbed_sigmoid_nodes: 已被吸收的 Sigmoid 节点下标。
	silu_mul_map: Dict[int, str] = {}
	absorbed_sigmoid_nodes: Set[int] = set()
	for idx, node in enumerate(graph.node):
		if node.op_type != "Mul" or len(node.input) != 2:
			continue
		a_name, b_name = node.input[0], node.input[1]
		for sig_cand, x_cand in ((a_name, b_name), (b_name, a_name)):
			if sig_cand not in producer_map:
				continue
			sig_idx, sig_node = producer_map[sig_cand]
			if sig_node.op_type != "Sigmoid" or len(sig_node.input) != 1:
				continue
			if sig_node.input[0] != x_cand:
				continue
			# 仅当 Sigmoid 输出唯一被该 Mul 消费且不是图输出、输入非静态常量时才安全规范化为 kw.silu。
			if consumer_count.get(sig_cand, 0) != 1 or sig_cand in graph_output_names:
				continue
			if x_cand in const_tensors or x_cand in transposed_consts:
				continue
			silu_mul_map[idx] = x_cand
			absorbed_sigmoid_nodes.add(sig_idx)
			break

	def require_kw_dtype(elem_type: int, ctx: str) -> str:
		if elem_type not in ONNX_TO_KW_DTYPE:
			raise ValueError(
				f"[export_onnx] Unsupported dtype enum {elem_type} at {ctx}; only FP32 and FP16 are supported"
			)
		return ONNX_TO_KW_DTYPE[elem_type]

	def is_const(name: str) -> bool:
		return name in const_tensors or name in transposed_consts

	def resolve_const_logical(name: str, ctx: str) -> Tuple[str, np.ndarray, str]:
		if name in const_tensors:
			sym, arr, et = const_tensors[name]
			return sym, arr, require_kw_dtype(et, ctx)
		if name in transposed_consts:
			sym, arr, et = transposed_consts[name]
			return sym, arr.T.copy(), require_kw_dtype(et, ctx)
		raise ValueError(f"[export_onnx] Expected constant tensor '{name}' at {ctx}")

	# 4) 按 ONNX 拓扑序遍历并借助 KwIRBuilder 发射 kw 方言。
	for idx, node in enumerate(graph.node):
		if idx in absorbed_sigmoid_nodes:
			continue
		op = node.op_type
		attrs = _get_attr_map(node)
		ctx = f"{op} '{node.name or node.output[0]}'"

		if op == "Constant":
			if "value" not in attrs:
				raise NotImplementedError(f"[export_onnx] {ctx}: only 'value' TensorProto attribute is supported")
			tp = attrs["value"].t
			out_name = node.output[0]
			const_tensors[out_name] = (builder.weight_symbol(out_name, out_name, "c"), numpy_helper.to_array(tp), int(tp.data_type))

		elif op == "Identity":
			in_name, out_name = node.input[0], node.output[0]
			if in_name in val_map:
				val_map[out_name] = val_map[in_name]
			elif in_name in const_tensors:
				const_tensors[out_name] = const_tensors[in_name]
			elif in_name in transposed_consts:
				transposed_consts[out_name] = transposed_consts[in_name]
			else:
				raise ValueError(f"[export_onnx] {ctx}: unknown input '{in_name}'")

		elif op == "Transpose":
			in_name, out_name = node.input[0], node.output[0]
			if not is_const(in_name):
				raise NotImplementedError(f"[export_onnx] {ctx}: runtime activation Transpose is unsupported")
			perm = _get_ints_attr(attrs, "perm")
			if in_name in const_tensors:
				sym, arr, et = const_tensors[in_name]
				if arr.ndim != 2:
					raise NotImplementedError(f"[export_onnx] {ctx}: only 2D constant Transpose is supported, got shape {arr.shape}")
				if perm is not None and perm != [1, 0]:
					raise NotImplementedError(f"[export_onnx] {ctx}: only perm=[1, 0] is supported, got {perm}")
				# 不复制权重数据，只记录逻辑转置别名，交给 Gemm/MatMul 与 transB 统一合并。
				transposed_consts[out_name] = (sym, arr, et)
			else:
				# 连续两次二维转置直接抵消回原始常量。
				sym, arr, et = transposed_consts[in_name]
				if perm is not None and perm != [1, 0]:
					raise NotImplementedError(f"[export_onnx] {ctx}: only perm=[1, 0] is supported, got {perm}")
				const_tensors[out_name] = (sym, arr, et)

		elif op == "Gemm":
			if len(node.input) < 2:
				raise ValueError(f"[export_onnx] {ctx}: expects at least (A, B) inputs")
			alpha = _get_float_attr(attrs, "alpha", 1.0)
			beta = _get_float_attr(attrs, "beta", 1.0)
			trans_a = _get_int_attr(attrs, "transA", 0)
			trans_b = _get_int_attr(attrs, "transB", 0)
			if alpha != 1.0:
				raise ValueError(f"[export_onnx] {ctx}: only alpha=1.0 is supported, got {alpha}")
			if trans_a != 0:
				raise ValueError(f"[export_onnx] {ctx}: only transA=0 is supported, got {trans_a}")
			if trans_b not in (0, 1):
				raise ValueError(f"[export_onnx] {ctx}: invalid transB={trans_b}")

			a_name, b_name = node.input[0], node.input[1]
			c_name = node.input[2] if len(node.input) >= 3 and node.input[2] != "" else None
			if c_name is not None and beta != 1.0:
				raise ValueError(f"[export_onnx] {ctx}: only beta=1.0 is supported when bias C is present, got {beta}")
			if a_name not in val_map:
				raise ValueError(f"[export_onnx] {ctx}: input A '{a_name}' must be a runtime activation")
			if not is_const(b_name):
				raise NotImplementedError(f"[export_onnx] {ctx}: non-constant weight B '{b_name}' is unsupported")

			# 合并 transB 与常量 Transpose 标记，彻底避免权重重复转置。
			b_is_transposed = b_name in transposed_consts
			b_sym, b_arr, b_et = transposed_consts[b_name] if b_is_transposed else const_tensors[b_name]
			b_kw_dt = require_kw_dtype(b_et, f"{ctx} weight '{b_name}'")
			if b_arr.ndim != 2:
				raise ValueError(f"[export_onnx] {ctx}: weight B must be 2D, got shape {b_arr.shape}")
			effective_trans_b = (trans_b == 1) ^ b_is_transposed
			w_layout = "NK" if effective_trans_b else "KN"

			c_sym: Optional[str] = None
			c_arr: Optional[np.ndarray] = None
			if c_name is not None:
				if not is_const(c_name):
					raise NotImplementedError(f"[export_onnx] {ctx}: non-constant bias C '{c_name}' is unsupported")
				c_sym, c_arr, c_kw_dt = resolve_const_logical(c_name, f"{ctx} bias '{c_name}'")
				if c_arr.ndim != 1:
					raise ValueError(f"[export_onnx] {ctx}: only 1D bias C is supported, got shape {c_arr.shape}")
				_ = c_kw_dt

			val_map[node.output[0]] = builder.emit_linear(
				val_map[a_name],
				w_sym=b_sym,
				w_arr=b_arr,
				w_dtype=b_kw_dt,
				w_layout=w_layout,
				b_sym=c_sym,
				b_arr=c_arr,
				ctx=ctx,
			)

		elif op == "MatMul":
			if len(node.input) != 2:
				raise ValueError(f"[export_onnx] {ctx}: expects exactly 2 inputs")
			a_name, b_name = node.input[0], node.input[1]
			if a_name not in val_map:
				raise ValueError(f"[export_onnx] {ctx}: input A '{a_name}' must be a runtime activation")
			lhs = val_map[a_name]
			if len(lhs.shape) != 2:
				raise ValueError(f"[export_onnx] {ctx}: only 2D MatMul is supported, got A={list(lhs.shape)}")

			if is_const(b_name):
				b_is_transposed = b_name in transposed_consts
				b_sym, b_arr, b_et = transposed_consts[b_name] if b_is_transposed else const_tensors[b_name]
				b_kw_dt = require_kw_dtype(b_et, f"{ctx} weight '{b_name}'")
				if b_arr.ndim != 2:
					raise ValueError(f"[export_onnx] {ctx}: only 2D constant RHS is supported, got shape {b_arr.shape}")
				w_layout = "NK" if b_is_transposed else "KN"
				val_map[node.output[0]] = builder.emit_linear(
					lhs,
					w_sym=b_sym,
					w_arr=b_arr,
					w_dtype=b_kw_dt,
					w_layout=w_layout,
					ctx=ctx,
				)
			else:
				if b_name not in val_map:
					raise ValueError(f"[export_onnx] {ctx}: unknown RHS '{b_name}'")
				rhs = val_map[b_name]
				if len(rhs.shape) != 2:
					raise ValueError(f"[export_onnx] {ctx}: only 2D MatMul is supported, got B={list(rhs.shape)}")
				# 双激活没有常量权重可作为精度依据，按 ONNX 两个操作数的共同类型对齐。
				dt = declared_dtype(a_name)
				if dt != declared_dtype(b_name):
					raise ValueError(f"[export_onnx] {ctx}: incompatible declared operand types")
				lhs = builder.emit_cast_if_needed(lhs, dt)
				rhs = builder.emit_cast_if_needed(rhs, dt)
				val_map[node.output[0]] = builder.emit_matmul(lhs, rhs, transpose_b=False, ctx=ctx)

		elif op == "Add":
			if len(node.input) != 2:
				raise ValueError(f"[export_onnx] {ctx}: expects exactly 2 inputs")
			a_name, b_name = node.input[0], node.input[1]
			a_is_const, b_is_const = is_const(a_name), is_const(b_name)
			if a_is_const and b_is_const:
				raise ValueError(f"[export_onnx] {ctx}: constant-only Add is unsupported")
			if a_is_const or b_is_const:
				c_name = a_name if a_is_const else b_name
				act_name = b_name if a_is_const else a_name
				if act_name not in val_map:
					raise ValueError(f"[export_onnx] {ctx}: missing activation '{act_name}'")
				c_sym, c_arr, _ = resolve_const_logical(c_name, f"{ctx} bias '{c_name}'")
				if c_arr.ndim != 1:
					raise ValueError(f"[export_onnx] {ctx}: constant Add only supports 1D bias, got shape {c_arr.shape}")
				b_shape, _ = builder.declare_weight(c_sym, c_arr, "f32", "1D")
				b_val = builder.emit_get_weight(c_sym, b_shape, "f32", ssa_prefix="b")
				val_map[node.output[0]] = builder.emit_bias_add(val_map[act_name], b_val, ctx=ctx)
			else:
				if a_name not in val_map or b_name not in val_map:
					raise ValueError(f"[export_onnx] {ctx}: missing activation input")
				val_map[node.output[0]] = builder.emit_binary_elemwise(val_map[a_name], val_map[b_name], "add", ctx)

		elif op == "Mul":
			if idx in silu_mul_map:
				x_name = silu_mul_map[idx]
				if x_name not in val_map:
					raise ValueError(f"[export_onnx] {ctx}: missing SiLU input '{x_name}'")
				val_map[node.output[0]] = builder.emit_silu(val_map[x_name])
			else:
				if len(node.input) != 2:
					raise ValueError(f"[export_onnx] {ctx}: expects exactly 2 inputs")
				a_name, b_name = node.input[0], node.input[1]
				if is_const(a_name) or is_const(b_name):
					raise ValueError(f"[export_onnx] {ctx}: scalar/constant Mul is unsupported")
				if a_name not in val_map or b_name not in val_map:
					raise ValueError(f"[export_onnx] {ctx}: missing activation input")
				val_map[node.output[0]] = builder.emit_binary_elemwise(val_map[a_name], val_map[b_name], "mul", ctx)

		elif op == "Relu":
			in_name = node.input[0]
			if in_name not in val_map:
				raise ValueError(f"[export_onnx] {ctx}: missing activation input '{in_name}'")
			val_map[node.output[0]] = builder.emit_relu(val_map[in_name])

		elif op == "Cast":
			in_name = node.input[0]
			if in_name not in val_map:
				raise NotImplementedError(f"[export_onnx] {ctx}: Cast on constant tensor is unsupported")
			if "to" not in attrs:
				raise ValueError(f"[export_onnx] {ctx}: missing 'to' attribute")
			dst_kw_dt = require_kw_dtype(int(attrs["to"].i), ctx)
			val_map[node.output[0]] = builder.emit_explicit_cast(val_map[in_name], declared_dtype(in_name), dst_kw_dt)

		elif op == "Softmax":
			in_name = node.input[0]
			if in_name not in val_map:
				raise ValueError(f"[export_onnx] {ctx}: missing activation input '{in_name}'")
			# ONNX opset 17 中 Softmax axis 默认值为 -1。
			axis = _get_int_attr(attrs, "axis", -1)
			val_map[node.output[0]] = builder.emit_softmax(val_map[in_name], dim=axis, target_dtype=None, ctx=ctx)

		elif op == "Sigmoid":
			raise NotImplementedError(
				f"[export_onnx] {ctx}: standalone or multi-consumer Sigmoid is unsupported "
				"(only single-consumer Sigmoid(x) * x -> kw.silu is normalized)"
			)

		else:
			raise NotImplementedError(f"[export_onnx] Unsupported ONNX op '{op}' (node='{node.name}')")

	out_vals: List[KwValue] = []
	for out in graph.output:
		if out.name not in val_map:
			raise ValueError(f"[export_onnx] Graph output '{out.name}' is not produced by any supported op")
		dims, _ = _extract_value_info_meta(out, f"output '{out.name}'")
		if val_map[out.name].shape != dims:
			raise ValueError(f"[export_onnx] Output shape mismatch for '{out.name}'")
		out_vals.append(val_map[out.name])
	builder.set_outputs(out_vals, output_dtype=output_dtype)

	mlir_path = builder.write_mlir(out_path / "model.mlir")
	return mlir_path, weights_raw_dir


if __name__ == "__main__":
	if len(sys.argv) != 3:
		print("Usage: python frontend/export_onnx.py <model.onnx> <out_dir>")
		sys.exit(1)
	mlir_p, w_dir = export_onnx_to_kw(sys.argv[1], sys.argv[2])
	print(f"[export_onnx] Exported {mlir_p} and weights under {w_dir}")

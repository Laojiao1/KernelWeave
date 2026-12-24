#!/usr/bin/env python3
"""KernelWeave 轻量 torch.fx 前端：将静态 PyTorch nn.Module 导出为 kw .mlir 与 weights_raw/*.bin。"""

import operator
import pathlib
import sys
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.passes.shape_prop import ShapeProp

# 支持以脚本方式直接运行 python frontend/export_fx.py。
if __package__ in (None, ""):
	sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from frontend.kw_builder import (  # noqa: E402
	KW_TO_NP_DTYPE,
	KwIRBuilder,
	KwValue,
)


TORCH_TO_KW_DTYPE = {
	torch.float32: "f32",
	torch.float16: "f16",
}


def _torch_dtype_to_kw(dtype: torch.dtype, ctx: str) -> str:
	if dtype not in TORCH_TO_KW_DTYPE:
		raise ValueError(
			f"[export_fx] Unsupported dtype {dtype} at {ctx}; only torch.float32 and torch.float16 are supported"
		)
	return TORCH_TO_KW_DTYPE[dtype]


def _tensor_to_numpy(tensor: torch.Tensor, target_torch_dtype: torch.dtype) -> np.ndarray:
	"""通过 uint8 原始字节视图转成 NumPy 数组，避免不同 NumPy 版本处理 float16 视图的细微差异。"""
	kw_dt = _torch_dtype_to_kw(target_torch_dtype, "tensor conversion")
	t = tensor.detach().to(dtype=target_torch_dtype).contiguous().cpu()
	raw = t.view(torch.uint8).numpy().tobytes()
	return np.frombuffer(raw, dtype=KW_TO_NP_DTYPE[kw_dt]).reshape(tuple(int(d) for d in t.shape)).copy()


def _resolve_attr(root: nn.Module, target: str) -> Any:
	"""沿点号路径从根模块逐级取出 get_attr 引用的参数或 Buffer。"""
	obj: Any = root
	for atom in target.split("."):
		if not hasattr(obj, atom):
			raise AttributeError(f"[export_fx] Missing attribute '{atom}' while resolving '{target}'")
		obj = getattr(obj, atom)
	return obj


def _declared_dtype(node: torch.fx.Node) -> str:
	meta = node.meta.get("tensor_meta")
	if meta is None:
		raise ValueError(f"[export_fx] Missing tensor_meta at '{node.name}'")
	return _torch_dtype_to_kw(meta.dtype, node.name)


def _reject_mutations(gm: torch.fx.GraphModule) -> None:
	"""ShapeProp 会执行一次前向，必须在此之前拦截可能改写输入的操作。"""
	for node in gm.graph.nodes:
		inplace = node.op == "call_method" and str(node.target).endswith("_")
		if node.op == "call_module":
			inplace = getattr(gm.get_submodule(node.target), "inplace", False)
		elif node.op == "call_function":
			inplace = node.target is torch.relu_ or node.kwargs.get("out") is not None
			if node.target in (F.relu, F.silu):
				inplace = node.kwargs.get("inplace", node.args[1] if len(node.args) > 1 else False)
		if inplace:
			raise NotImplementedError(f"[export_fx] In-place or out= operation unsupported at '{node.name}'")


def _extract_softmax_args(node: torch.fx.Node) -> Tuple[Optional[int], Optional[torch.dtype]]:
	"""从 F.softmax / torch.softmax / tensor.softmax 节点解析 dim 与可选 dtype 参数。"""
	dim = node.kwargs.get("dim", None)
	if dim is None and len(node.args) >= 2:
		dim = node.args[1]
	# F.softmax 的第 3 个参数为 _stacklevel，torch.softmax 和 Tensor.softmax 的为 dtype。
	index = 3 if node.target is F.softmax else 2
	dtype = node.kwargs.get("dtype", node.args[index] if len(node.args) > index else None)
	return dim, dtype


def export_fx_to_kw(
	model: nn.Module,
	example_inputs: Union[torch.Tensor, Sequence[torch.Tensor]],
	out_dir: Union[str, pathlib.Path],
	output_dtype: Optional[str] = None,
) -> Tuple[pathlib.Path, pathlib.Path]:
	"""将 PyTorch nn.Module 静态图导出为 <out_dir>/model.mlir 与 <out_dir>/weights_raw/*.bin。

	精度语义严格对齐 KernelWeave V2/V3：
	- nn.Linear 权重保持原 FP16/FP32 精度；若输入 IR 精度与权重不匹配，自动插入显式 kw.cast；
	- kw.matmul 输出、kw.bias_add、kw.relu、kw.silu、kw.mul、kw.add 统一在 FP32 域执行（Bias 自动以 FP32 落盘）；
	- 最终输出默认保留自然 IR 精度，传入 output_dtype='f16' 或 'f32' 时自动补尾 cast。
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
	builder = KwIRBuilder(weights_raw_dir, frontend_tag="export_fx")

	model.eval()
	with torch.no_grad():
		gm = torch.fx.symbolic_trace(model)
		_reject_mutations(gm)
		# 利用 ShapeProp 在真实样例输入上跑一遍元数据前向，获取每个 FX 节点的精确静态 shape 与 dtype。
		ShapeProp(gm).propagate(*inputs_tuple)

	named_modules = dict(gm.named_modules())
	val_map: Dict[torch.fx.Node, KwValue] = {}
	attr_tensors: Dict[torch.fx.Node, Tuple[str, torch.Tensor]] = {}

	def emit_linear_node(
		node: torch.fx.Node,
		in_node: torch.fx.Node,
		w_sym: str,
		w_tensor: torch.Tensor,
		b_sym: Optional[str],
		b_tensor: Optional[torch.Tensor],
		ctx: str,
	) -> None:
		w_kw_dt = _torch_dtype_to_kw(w_tensor.dtype, f"weight @{w_sym}")
		w_arr = _tensor_to_numpy(w_tensor, w_tensor.dtype)
		b_arr = _tensor_to_numpy(b_tensor, torch.float32) if b_tensor is not None else None
		val_map[node] = builder.emit_linear(
			val_map[in_node],
			w_sym=w_sym,
			w_arr=w_arr,
			w_dtype=w_kw_dt,
			w_layout="NK",
			b_sym=b_sym,
			b_arr=b_arr,
			ctx=ctx,
		)

	def emit_binary_node(node: torch.fx.Node, lhs_arg: Any, rhs_arg: Any, op_name: str, ctx: str) -> None:
		if not isinstance(lhs_arg, torch.fx.Node) or not isinstance(rhs_arg, torch.fx.Node):
			raise ValueError(f"[export_fx] {ctx} requires two Tensor operands (scalar ops are unsupported)")
		val_map[node] = builder.emit_binary_elemwise(val_map[lhs_arg], val_map[rhs_arg], op_name, ctx)

	def emit_softmax_node(
		node: torch.fx.Node,
		in_node: torch.fx.Node,
		dim: Optional[int],
		target_torch_dtype: Optional[torch.dtype],
		ctx: str,
	) -> None:
		target_kw_dt = _torch_dtype_to_kw(target_torch_dtype, ctx) if target_torch_dtype is not None else None
		cur = val_map[in_node]
		if target_kw_dt is not None:
			cur = builder.emit_explicit_cast(cur, _declared_dtype(in_node), target_kw_dt)
		val_map[node] = builder.emit_softmax(cur, dim, None, ctx)

	for node in gm.graph.nodes:
		if node.op == "placeholder":
			meta = node.meta.get("tensor_meta")
			if meta is None:
				raise ValueError(f"[export_fx] Missing tensor_meta on input '{node.name}'")
			kw_dt = _torch_dtype_to_kw(meta.dtype, f"input '{node.name}'")
			val_map[node] = builder.add_input(meta.shape, kw_dt, f"input '{node.name}'")

		elif node.op == "get_attr":
			# 裸 nn.Linear 或函数式 F.linear 经 symbolic_trace 后会把参数抽成 get_attr 节点。
			raw_attr = _resolve_attr(gm, str(node.target))
			if not isinstance(raw_attr, torch.Tensor):
				raise ValueError(
					f"[export_fx] Unsupported non-Tensor get_attr '{node.target}' ({type(raw_attr).__name__})"
				)
			attr_tensors[node] = (builder.weight_symbol(id(raw_attr), str(node.target), "attr"), raw_attr)

		elif node.op == "call_module":
			submod = named_modules[node.target]
			if isinstance(submod, nn.Linear):
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.Linear '{node.target}' expects exactly 1 tensor input")
				w_sym = builder.weight_symbol(id(submod.weight), str(node.target), "w")
				b_sym = builder.weight_symbol(id(submod.bias), str(node.target), "b") if submod.bias is not None else None
				emit_linear_node(node, node.args[0], w_sym, submod.weight, b_sym, submod.bias, str(node.target))

			elif isinstance(submod, nn.ReLU):
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.ReLU '{node.target}' expects 1 tensor input")
				val_map[node] = builder.emit_relu(val_map[node.args[0]])

			elif isinstance(submod, nn.Identity):
				val_map[node] = val_map[node.args[0]]

			elif isinstance(submod, nn.SiLU):
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.SiLU '{node.target}' expects 1 tensor input")
				val_map[node] = builder.emit_silu(val_map[node.args[0]])

			elif isinstance(submod, nn.Softmax):
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.Softmax '{node.target}' expects 1 tensor input")
				emit_softmax_node(node, node.args[0], submod.dim, None, f"nn.Softmax '{node.target}'")

			else:
				raise NotImplementedError(
					f"[export_fx] Unsupported nn.Module '{type(submod).__name__}' (target='{node.target}')"
				)

		elif node.op == "call_function":
			if node.target in (F.relu, torch.relu):
				val_map[node] = builder.emit_relu(val_map[node.args[0]])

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
				emit_linear_node(node, in_node, w_sym, w_tensor, b_sym, b_tensor, str(node.name))

			elif node.target is F.silu:
				if len(node.args) < 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] F.silu '{node.name}' expects 1 tensor input")
				val_map[node] = builder.emit_silu(val_map[node.args[0]])

			elif node.target in (operator.mul, torch.mul):
				if len(node.args) < 2:
					raise ValueError(f"[export_fx] mul '{node.name}' expects 2 operands")
				emit_binary_node(node, node.args[0], node.args[1], "mul", f"mul '{node.name}'")

			elif node.target in (operator.add, torch.add):
				if len(node.args) < 2:
					raise ValueError(f"[export_fx] add '{node.name}' expects 2 operands")
				if node.kwargs.get("alpha", 1) != 1:
					raise ValueError(f"[export_fx] add '{node.name}' only supports alpha=1")
				emit_binary_node(node, node.args[0], node.args[1], "add", f"add '{node.name}'")

			elif node.target in (F.softmax, torch.softmax):
				if len(node.args) < 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] softmax '{node.name}' expects 1 tensor input")
				dim, target_dt = _extract_softmax_args(node)
				emit_softmax_node(node, node.args[0], dim, target_dt, f"softmax '{node.name}'")

			else:
				raise NotImplementedError(f"[export_fx] Unsupported function op: {node.target}")

		elif node.op == "call_method":
			in_node = node.args[0]
			if node.target in ("half", "float", "to"):
				# .to(other) 的目标类型由 ShapeProp 给出，纯设备迁移不新增舍入边界。
				has_dtype = (
					node.target != "to"
					or node.kwargs.get("dtype") is not None
					or node.kwargs.get("other") is not None
					or any(isinstance(a, (torch.dtype, torch.fx.Node, torch.Tensor)) for a in node.args[1:])
				)
				cur = val_map[in_node]
				if has_dtype:
					cur = builder.emit_explicit_cast(cur, _declared_dtype(in_node), _declared_dtype(node))
				val_map[node] = cur

			elif node.target == "relu":
				val_map[node] = builder.emit_relu(val_map[in_node])

			elif node.target == "mul":
				if len(node.args) < 2:
					raise ValueError(f"[export_fx] .mul() at '{node.name}' expects 1 argument")
				emit_binary_node(node, in_node, node.args[1], "mul", f".mul() at '{node.name}'")

			elif node.target == "add":
				if len(node.args) < 2:
					raise ValueError(f"[export_fx] .add() at '{node.name}' expects 1 argument")
				if node.kwargs.get("alpha", 1) != 1:
					raise ValueError(f"[export_fx] .add() at '{node.name}' only supports alpha=1")
				emit_binary_node(node, in_node, node.args[1], "add", f".add() at '{node.name}'")

			elif node.target == "softmax":
				dim, target_dt = _extract_softmax_args(node)
				emit_softmax_node(node, in_node, dim, target_dt, f".softmax() at '{node.name}'")

			else:
				raise NotImplementedError(f"[export_fx] Unsupported tensor method: .{node.target}()")

		elif node.op == "output":
			raw_out = node.args[0]
			out_nodes = list(raw_out) if isinstance(raw_out, (tuple, list)) else [raw_out]
			out_vals = []
			for out_n in out_nodes:
				if not isinstance(out_n, torch.fx.Node):
					raise ValueError(f"[export_fx] Unsupported non-Node return value: {out_n}")
				out_vals.append(val_map[out_n])
			builder.set_outputs(out_vals, output_dtype=output_dtype)

		else:
			raise NotImplementedError(f"[export_fx] Unsupported FX node op '{node.op}' (target='{node.target}')")

	mlir_path = builder.write_mlir(out_path / "model.mlir")
	return mlir_path, weights_raw_dir


if __name__ == "__main__":
	# 独立命令行冒烟示例：导出一个两层 FP16 MLP 到 build/fx_demo
	demo = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 64)).half()
	demo_x = torch.randn(128, 128, dtype=torch.float16)
	out = pathlib.Path(__file__).resolve().parent.parent / "build" / "fx_demo"
	mlir_p, w_dir = export_fx_to_kw(demo, demo_x, out)
	print(f"[export_fx] Exported {mlir_p} and weights under {w_dir}")

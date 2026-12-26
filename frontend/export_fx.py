#!/usr/bin/env python3
"""KernelWeave 轻量 torch.fx 前端：将静态 PyTorch nn.Module 导出为 kw .mlir 与 weights_raw/*.bin。"""

import inspect
import operator
import pathlib
import sys
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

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
from frontend.llama_block import RMSNorm, RotaryEmbedding  # noqa: E402


# V4 自定义叶子模块集合：在 FX 追踪期保留高级语义节点，避免展开成大量细碎算子。
KW_LEAF_MODULE_TYPES: Tuple[type, ...] = (RMSNorm, RotaryEmbedding)
# 导出器具有固定语义映射的标准 PyTorch 模块集合；仅允许精确类型匹配，防止自定义子类被静默丢弃覆写逻辑。
_SUPPORTED_EXACT_MODULE_TYPES: Tuple[type, ...] = (
	nn.Linear,
	nn.ReLU,
	nn.Identity,
	nn.SiLU,
	nn.Softmax,
)


def _check_static_shape(x: torch.Tensor, expected: Tuple[int, ...], idx: int) -> torch.Tensor:
	"""校验静态维度并原样返回输入，供入口检查和嵌套模块的中间值检查共用。"""
	if isinstance(x, torch.fx.Proxy):
		return x
	if not isinstance(x, torch.Tensor):
		raise TypeError(f"[export_fx] Expected a tensor at input {idx}, got {type(x).__name__}")
	if tuple(x.shape) != expected:
		raise ValueError(
			f"[export_fx] Static input contract mismatch at input {idx}: "
			f"expected {expected}, got {tuple(x.shape)}"
		)
	return x


def _validate_static_input_contract(module: nn.Module, inputs: Tuple[Any, ...]) -> None:
	"""若模块声明了 kw_expected_input_shapes，则在真实张量执行与导出入口强制校验静态输入形状。"""
	expected_shapes = getattr(module, "kw_expected_input_shapes", None)
	if expected_shapes is None:
		return
	if len(inputs) != len(expected_shapes):
		raise ValueError(
			f"[export_fx] Static input contract arity mismatch: expected {len(expected_shapes)} inputs, got {len(inputs)}"
		)
	for idx, (inp, expected) in enumerate(zip(inputs, expected_shapes)):
		if expected is not None:
			_check_static_shape(inp, expected, idx)


def _contract_pre_hook(mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
	if kwargs:
		bound = inspect.signature(mod.forward).bind(*args, **kwargs)
		bound.apply_defaults()
		args = tuple(bound.arguments.values())
	_validate_static_input_contract(mod, args)


def _attach_static_input_contract(gm: torch.fx.GraphModule, expected_shapes: Optional[Sequence]) -> None:
	"""将静态输入契约挂到 GraphModule 上并幂等注册 pre-hook，保证直接调用 gm(...) 也能拦截非法形状。"""
	placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
	shapes = [None] * len(placeholders) if expected_shapes is None else list(expected_shapes)
	if len(shapes) != len(placeholders):
		raise ValueError("[export_fx] Static input contract does not match FX placeholders")
	for idx, node in enumerate(placeholders):
		inferred = node.meta.get("kw_expected_shape")
		if shapes[idx] is not None:
			shapes[idx] = tuple(int(d) for d in shapes[idx])
			if inferred is not None and shapes[idx] != inferred:
				raise ValueError(f"[export_fx] Conflicting static shapes for '{node.name}'")
		else:
			shapes[idx] = inferred
	if all(shape is None for shape in shapes):
		return
	gm.kw_expected_input_shapes = tuple(shapes)
	if getattr(gm, "_kw_static_input_hook_installed", False):
		return
	gm.register_forward_pre_hook(_contract_pre_hook, with_kwargs=True)
	gm._kw_static_input_hook_installed = True


class KwFXTracer(torch.fx.Tracer):
	"""KernelWeave 统一 FX 追踪器，仅将精确匹配的自定义算子模块保留为叶子节点。"""

	def __init__(self, leaf_module_types: Tuple[type, ...] = KW_LEAF_MODULE_TYPES) -> None:
		super().__init__()
		self._leaf_module_types = tuple(leaf_module_types)

	def is_leaf_module(self, m: nn.Module, module_qualified_name: str) -> bool:
		# 精确类型匹配，避免覆写了 forward 的自定义子类被误判为内建叶子模块。
		if type(m) in self._leaf_module_types:
			return True
		return super().is_leaf_module(m, module_qualified_name)

	def call_module(self, m: nn.Module, forward: Callable, args: Tuple, kwargs: Dict) -> Any:
		# 子模块会被 FX 展开，必须在其输入仍与形参对应时保留静态契约。
		shapes = getattr(m, "kw_expected_input_shapes", None)
		if shapes is not None:
			bound = inspect.signature(m.forward).bind(*args, **kwargs)
			bound.apply_defaults()
			if len(bound.arguments) != len(shapes):
				raise ValueError("[export_fx] Static input contract does not match submodule inputs")
			for idx, (name, shape) in enumerate(zip(bound.arguments, shapes)):
				if shape is None:
					continue
				x = bound.arguments[name]
				expected = tuple(int(d) for d in shape)
				if not isinstance(x, torch.fx.Proxy):
					_check_static_shape(x, expected, idx)
				elif x.node.op == "placeholder":
					if x.node.meta.setdefault("kw_expected_shape", expected) != expected:
						raise ValueError(f"[export_fx] Conflicting static shapes for '{x.node.name}'")
				else:
					# 中间值可能已改变形状，不能把它的约束套到外层输入上。
					bound.arguments[name] = self.create_proxy(
						"call_function", _check_static_shape, (x, expected, idx), {}
					)
			args, kwargs = bound.args, bound.kwargs
		return super().call_module(m, forward, args, kwargs)


def trace_fx_module(
	model: nn.Module,
	leaf_module_types: Tuple[type, ...] = KW_LEAF_MODULE_TYPES,
) -> torch.fx.GraphModule:
	"""统一追踪入口；对已追踪的 GraphModule 直接透传，避免默认 Tracer 二次钻入叶子模块报错。"""
	if isinstance(model, torch.fx.GraphModule):
		gm = model
	else:
		tracer = KwFXTracer(leaf_module_types=leaf_module_types)
		gm = torch.fx.GraphModule(model, tracer.trace(model))
	_attach_static_input_contract(gm, getattr(model, "kw_expected_input_shapes", None))
	return gm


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


def _validate_before_shape_prop(gm: torch.fx.GraphModule) -> None:
	"""ShapeProp 会实际执行前向，必须先拒绝未知叶子模块和原地写入。"""
	for node in gm.graph.nodes:
		inplace = node.op == "call_method" and str(node.target).endswith("_")
		if node.op == "call_module":
			submod = gm.get_submodule(node.target)
			if type(submod) not in _SUPPORTED_EXACT_MODULE_TYPES:
				for base in _SUPPORTED_EXACT_MODULE_TYPES:
					if isinstance(submod, base):
						raise NotImplementedError(
							f"[export_fx] Unsupported custom subclass '{type(submod).__name__}' "
							f"of '{base.__name__}' (target='{node.target}')"
						)
				raise NotImplementedError(
					f"[export_fx] Unsupported nn.Module '{type(submod).__name__}' (target='{node.target}')"
				)
			inplace = getattr(submod, "inplace", False)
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

SUPPORTED_PRECISION_MODES = ("v3_compat", "preserve_source")


def _is_row_major_contiguous(shape: Sequence[int], stride: Sequence[int]) -> bool:
	"""对齐 PyTorch Tensor.is_contiguous() 语义：跳过长度为 1 的单元素维度。"""
	if len(shape) != len(stride):
		return False
	expected = 1
	for size, st in zip(reversed(shape), reversed(stride)):
		size_i = int(size)
		st_i = int(st)
		if size_i == 1:
			continue
		if st_i != expected:
			return False
		expected *= size_i
	return True


def _is_contiguous_node(node: torch.fx.Node) -> bool:
	meta = node.meta.get("tensor_meta")
	if meta is None:
		raise ValueError(f"[export_fx] Missing tensor_meta at '{node.name}'")
	return _is_row_major_contiguous(meta.shape, meta.stride)


def _normalize_axis(axis: int, rank: int, ctx: str) -> int:
	norm = int(axis)
	if norm < 0:
		norm += rank
	if norm < 0 or norm >= rank:
		raise ValueError(f"[export_fx] Axis {axis} out of range for rank {rank} at {ctx}")
	return norm


def _extract_transpose_perm(node: torch.fx.Node, rank: int, ctx: str) -> Tuple[int, ...]:
	if node.op == "call_method":
		if len(node.args) >= 3:
			dim0, dim1 = node.args[1], node.args[2]
		else:
			dim0 = node.kwargs.get("dim0")
			dim1 = node.kwargs.get("dim1")
	else:
		if len(node.args) >= 3:
			dim0, dim1 = node.args[1], node.args[2]
		else:
			dim0 = node.kwargs.get("dim0")
			dim1 = node.kwargs.get("dim1")
	if dim0 is None or dim1 is None:
		raise ValueError(f"[export_fx] Missing dim0/dim1 for transpose at {ctx}")
	d0 = _normalize_axis(dim0, rank, ctx)
	d1 = _normalize_axis(dim1, rank, ctx)
	perm = list(range(rank))
	perm[d0], perm[d1] = perm[d1], perm[d0]
	return tuple(perm)


def _extract_permute_perm(node: torch.fx.Node, rank: int, ctx: str) -> Tuple[int, ...]:
	if node.op == "call_method":
		raw_dims = node.kwargs.get("dims", node.args[1:])
	else:
		raw_dims = node.kwargs.get("dims", node.args[1] if len(node.args) >= 2 else ())
	if len(raw_dims) == 1 and isinstance(raw_dims[0], (tuple, list)):
		raw_dims = raw_dims[0]
	if len(raw_dims) != rank:
		raise ValueError(f"[export_fx] permute expects {rank} dims at {ctx}, got {len(raw_dims)}")
	return tuple(_normalize_axis(d, rank, ctx) for d in raw_dims)


def export_fx_to_kw(
	model: nn.Module,
	example_inputs: Union[torch.Tensor, Sequence[torch.Tensor]],
	out_dir: Union[str, pathlib.Path],
	output_dtype: Optional[str] = None,
	precision_mode: str = "v3_compat",
) -> Tuple[pathlib.Path, pathlib.Path]:
	"""将 PyTorch nn.Module 静态图导出为 <out_dir>/model.mlir 与 <out_dir>/weights_raw/*.bin。

	精度语义严格对齐 KernelWeave V2/V3：
	- nn.Linear 权重保持原 FP16/FP32 精度；若输入 IR 精度与权重不匹配，自动插入显式 kw.cast；
	- kw.matmul 输出、kw.bias_add、kw.relu、kw.silu、kw.mul、kw.add 统一在 FP32 域执行（Bias 自动以 FP32 落盘）；
	- 最终输出默认保留自然 IR 精度，传入 output_dtype='f16' 或 'f32' 时自动补尾 cast。
	"""
	if precision_mode not in SUPPORTED_PRECISION_MODES:
		raise ValueError(
			f"[export_fx] Invalid precision_mode '{precision_mode}', "
			f"expected one of {SUPPORTED_PRECISION_MODES}"
		)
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
		gm = trace_fx_module(model)
		# 在 ShapeProp 前先校验静态输入契约，防止非法输入形状通过等元素 reshape 或广播进入 IR 导出。
		_validate_static_input_contract(gm, inputs_tuple)
		_validate_before_shape_prop(gm)
		# 利用 ShapeProp 在真实样例输入上跑一遍元数据前向，获取每个 FX 节点的精确静态 shape 与 dtype。
		ShapeProp(gm).propagate(*inputs_tuple)

	named_modules = dict(gm.named_modules())
	val_map: Dict[torch.fx.Node, KwValue] = {}
	attr_tensors: Dict[torch.fx.Node, Tuple[str, torch.Tensor]] = {}

	preserve_source = (precision_mode == "preserve_source")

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
		out_dt = _declared_dtype(node) if preserve_source else None
		val_map[node] = builder.emit_linear(
			val_map[in_node],
			w_sym=w_sym,
			w_arr=w_arr,
			w_dtype=w_kw_dt,
			w_layout="NK",
			b_sym=b_sym,
			b_arr=b_arr,
			ctx=ctx,
			output_dtype=out_dt,
		)

	def emit_relu_node(node: torch.fx.Node, in_node: torch.fx.Node) -> None:
		cur = builder.emit_relu(val_map[in_node])
		if preserve_source:
			cur = builder.emit_cast_if_needed(cur, _declared_dtype(node))
		val_map[node] = cur

	def emit_silu_node(node: torch.fx.Node, in_node: torch.fx.Node) -> None:
		target_dt = _declared_dtype(node) if preserve_source else "f32"
		val_map[node] = builder.emit_silu(val_map[in_node], target_dtype=target_dt)

	def emit_binary_node(node: torch.fx.Node, lhs_arg: Any, rhs_arg: Any, op_name: str, ctx: str) -> None:
		if not isinstance(lhs_arg, torch.fx.Node) or not isinstance(rhs_arg, torch.fx.Node):
			raise ValueError(f"[export_fx] {ctx} requires two Tensor operands (scalar ops are unsupported)")
		if preserve_source:
			lhs_dt = _declared_dtype(lhs_arg)
			rhs_dt = _declared_dtype(rhs_arg)
			if lhs_dt != rhs_dt:
				raise ValueError(
					f"[export_fx] {ctx} mixed precision ({lhs_dt} vs {rhs_dt}) is unsupported in preserve_source mode"
				)
			target_dt = _declared_dtype(node)
		else:
			target_dt = "f32"
		val_map[node] = builder.emit_binary_elemwise(
			val_map[lhs_arg], val_map[rhs_arg], op_name, ctx, target_dtype=target_dt
		)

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
		# placeholder 分支：入口拒绝非连续张量，防止后续零拷贝 reshape 静默误读。
		if node.op == "placeholder":
			meta = node.meta.get("tensor_meta")
			if meta is None:
				raise ValueError(f"[export_fx] Missing tensor_meta on input '{node.name}'")
			if not _is_contiguous_node(node):
				raise ValueError(f"[export_fx] Non-contiguous input '{node.name}' is unsupported")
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
			submod_type = type(submod)
			# 使用精确类型匹配而非 isinstance，防止预追踪 GraphModule 中覆写了 forward 的子类静默丢失计算语义。
			if submod_type is nn.Linear:
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.Linear '{node.target}' expects exactly 1 tensor input")
				w_sym = builder.weight_symbol(id(submod.weight), str(node.target), "w")
				b_sym = builder.weight_symbol(id(submod.bias), str(node.target), "b") if submod.bias is not None else None
				emit_linear_node(node, node.args[0], w_sym, submod.weight, b_sym, submod.bias, str(node.target))

			elif submod_type is nn.ReLU:
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.ReLU '{node.target}' expects 1 tensor input")
				emit_relu_node(node, node.args[0])

			elif submod_type is nn.Identity:
				val_map[node] = val_map[node.args[0]]

			elif submod_type is nn.SiLU:
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.SiLU '{node.target}' expects 1 tensor input")
				emit_silu_node(node, node.args[0])

			elif submod_type is nn.Softmax:
				if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
					raise ValueError(f"[export_fx] nn.Softmax '{node.target}' expects 1 tensor input")
				emit_softmax_node(node, node.args[0], submod.dim, None, f"nn.Softmax '{node.target}'")

			else:
				raise NotImplementedError(
					f"[export_fx] Unsupported nn.Module '{submod_type.__name__}' (target='{node.target}')"
				)

		elif node.op == "call_function":
			if node.target is _check_static_shape:
				# ShapeProp 已在静态样例上验证该中间值，IR 直接复用原值。
				val_map[node] = val_map[node.args[0]]

			elif node.target in (F.relu, torch.relu):
				emit_relu_node(node, node.args[0])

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
				emit_silu_node(node, node.args[0])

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

			elif node.target in (torch.reshape, torch.flatten):
				in_node = node.args[0]
				if not isinstance(in_node, torch.fx.Node):
					raise ValueError(f"[export_fx] {node.target} expects a Tensor input at '{node.name}'")
				if not _is_contiguous_node(in_node):
					raise ValueError(
						f"[export_fx] Non-contiguous input to {node.target} at '{node.name}' "
						"is unsupported (insert .contiguous() before reshape/flatten)"
					)
				meta = node.meta.get("tensor_meta")
				val_map[node] = builder.emit_reshape(val_map[in_node], meta.shape, ctx=str(node.name))

			elif node.target is torch.transpose:
				in_node = node.args[0]
				if not isinstance(in_node, torch.fx.Node):
					raise ValueError(f"[export_fx] torch.transpose expects a Tensor input at '{node.name}'")
				perm = _extract_transpose_perm(node, len(val_map[in_node].shape), str(node.name))
				val_map[node] = builder.emit_transpose(val_map[in_node], perm, ctx=str(node.name))

			elif node.target is torch.permute:
				in_node = node.args[0]
				if not isinstance(in_node, torch.fx.Node):
					raise ValueError(f"[export_fx] torch.permute expects a Tensor input at '{node.name}'")
				perm = _extract_permute_perm(node, len(val_map[in_node].shape), str(node.name))
				val_map[node] = builder.emit_transpose(val_map[in_node], perm, ctx=str(node.name))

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
				emit_relu_node(node, in_node)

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

			elif node.target in ("reshape", "view", "flatten"):
				if not _is_contiguous_node(in_node):
					raise ValueError(
						f"[export_fx] Non-contiguous input to .{node.target}() at '{node.name}' "
						"is unsupported (insert .contiguous() before reshape/view/flatten)"
					)
				meta = node.meta.get("tensor_meta")
				val_map[node] = builder.emit_reshape(val_map[in_node], meta.shape, ctx=str(node.name))

			elif node.target == "transpose":
				perm = _extract_transpose_perm(node, len(val_map[in_node].shape), str(node.name))
				val_map[node] = builder.emit_transpose(val_map[in_node], perm, ctx=str(node.name))

			elif node.target == "permute":
				perm = _extract_permute_perm(node, len(val_map[in_node].shape), str(node.name))
				val_map[node] = builder.emit_transpose(val_map[in_node], perm, ctx=str(node.name))

			elif node.target == "contiguous":
				mem_fmt = node.kwargs.get(
					"memory_format",
					node.args[1] if len(node.args) > 1 else torch.contiguous_format,
				)
				if mem_fmt is not torch.contiguous_format:
					raise ValueError(f"[export_fx] Unsupported memory_format '{mem_fmt}' at '{node.name}'")
				# KernelWeave 的 transpose 与计算核输出均为连续布局，此处直接透传 SSA 值。
				val_map[node] = val_map[in_node]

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

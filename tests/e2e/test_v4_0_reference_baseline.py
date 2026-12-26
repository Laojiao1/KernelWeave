#!/usr/bin/env python3
"""KernelWeave V4.0 基线验证：Mini-LLaMA 适配模型、统一 FX Tracer、精确类型匹配、静态输入契约与依赖断言。"""

from collections import Counter
import importlib.util
import operator
import pathlib
import sys
import tempfile
from typing import Dict, List, Tuple
from unittest import TestCase

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.passes.shape_prop import ShapeProp

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from frontend.export_fx import KwFXTracer, export_fx_to_kw, trace_fx_module  # noqa: E402
from frontend.llama_block import (  # noqa: E402
	AdaptedMiniLlamaBlock,
	RMSNorm,
	RotaryEmbedding,
	V4_DEFAULT_CONFIG,
	V4_TOLERANCE_BASELINE,
)


TEST_SHAPES = (
	(1, 16, 512),
	(2, 17, 512),
	(1, 128, 512),
	(1, 512, 512),
)


def load_operator_engine_ref_class() -> type:
	"""只读加载 OperatorEngine 的 TorchTransformerBlock 作为 V4.0 外部参照基线。"""
	ref_path = KW_ROOT.parent / "OperatorEngine" / "examples" / "transformer_block.py"
	if not ref_path.is_file():
		raise FileNotFoundError(f"Missing reference file: {ref_path}")
	spec = importlib.util.spec_from_file_location("oe_transformer_block", str(ref_path))
	if spec is None or spec.loader is None:
		raise RuntimeError(f"Failed to create module spec for {ref_path}")
	mod = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(mod)
	return mod.TorchTransformerBlock


def build_ref_block(ref_cls: type, device: str, randomize_norms: bool = False) -> nn.Module:
	torch.manual_seed(42)
	ref = ref_cls(
		hidden_size=int(V4_DEFAULT_CONFIG["hidden_size"]),
		num_heads=int(V4_DEFAULT_CONFIG["num_heads"]),
		intermediate_size=int(V4_DEFAULT_CONFIG["intermediate_size"]),
		rms_norm_eps=float(V4_DEFAULT_CONFIG["rms_norm_eps"]),
		rope_theta=float(V4_DEFAULT_CONFIG["rope_theta"]),
	).to(device=device, dtype=torch.float16).eval()
	if randomize_norms:
		# 将两个 RMSNorm 权重设为不同的非均匀随机值，防止遗漏权重拷贝或拷错分支时被全 1 默认值掩盖。
		with torch.no_grad():
			ref.input_norm.weight.copy_(1.0 + 0.25 * torch.randn_like(ref.input_norm.weight))
			ref.post_attention_norm.weight.copy_(1.0 + 0.25 * torch.randn_like(ref.post_attention_norm.weight))
	return ref


def compute_error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> Tuple[float, float]:
	a = actual.detach().float().cpu()
	e = expected.detach().float().cpu()
	if not torch.isfinite(a).all():
		raise AssertionError("Non-finite values (NaN/Inf) detected in actual output")
	if not torch.isfinite(e).all():
		raise AssertionError("Non-finite values (NaN/Inf) detected in expected output")
	diff = (a - e).abs()
	max_abs = float(diff.max().item())
	denom = e.abs().clamp_min(1e-6)
	max_rel = float((diff / denom).max().item())
	return max_abs, max_rel


def assert_bit_exact(label: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
	"""要求逐比特一致时直接比较 uint8 原始字节视图，防止 +0.0 与 -0.0 在数值相等检查下蒙混过关。"""
	if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
		raise AssertionError(f"[FAIL] {label}: non-finite values detected")
	if actual.dtype != expected.dtype or actual.shape != expected.shape:
		raise AssertionError(
			f"[FAIL] {label}: metadata mismatch ({actual.dtype} {tuple(actual.shape)} vs "
			f"{expected.dtype} {tuple(expected.shape)})"
		)
	a_bytes = actual.detach().contiguous().cpu().view(torch.uint8)
	e_bytes = expected.detach().contiguous().cpu().view(torch.uint8)
	if not torch.equal(a_bytes, e_bytes):
		raise AssertionError(f"[FAIL] {label}: raw bytes differ")


def _single_user_method(node: torch.fx.Node, method_name: str) -> torch.fx.Node:
	users = list(node.users.keys())
	if len(users) != 1:
		raise AssertionError(f"Expected 1 user for '{node.name}' before .{method_name}(), got {len(users)}")
	user = users[0]
	if user.op != "call_method" or user.target != method_name or user.args[0] is not node:
		raise AssertionError(f"Expected .{method_name}() consuming '{node.name}', got {user}")
	return user


def _follow_method_chain(start: torch.fx.Node, methods: Tuple[str, ...]) -> torch.fx.Node:
	cur = start
	for method_name in methods:
		cur = _single_user_method(cur, method_name)
	return cur


def verify_fx_graph_structure(gm: torch.fx.GraphModule, expected_shape: Tuple[int, int, int]) -> Dict[str, int]:
	"""断言静态 FX 图中保留了预期的 Transformer 高级算子语义与关键数据依赖关系。"""
	nodes = list(gm.graph.nodes)
	if len(nodes) != 30:
		raise AssertionError(f"Expected 30 FX nodes, got {len(nodes)}:\n{gm.graph}")

	named_modules = dict(gm.named_modules())
	counts: Counter = Counter()
	mod_nodes: Dict[str, torch.fx.Node] = {}
	rope_nodes: List[torch.fx.Node] = []
	add_nodes: List[torch.fx.Node] = []
	placeholder_node = None
	sdpa_node = None
	silu_node = None
	mul_node = None
	output_node = None

	for node in nodes:
		if node.op == "placeholder":
			counts["placeholder"] += 1
			placeholder_node = node
		elif node.op == "output":
			counts["output"] += 1
			output_node = node
		elif node.op == "call_module":
			submod = named_modules[node.target]
			submod_type = type(submod)
			if submod_type is RMSNorm:
				counts["rms_norm"] += 1
				mod_nodes[node.target] = node
			elif submod_type is RotaryEmbedding:
				counts["rope"] += 1
				rope_nodes.append(node)
			elif submod_type is nn.Linear:
				counts["linear"] += 1
				mod_nodes[node.target] = node
			else:
				raise AssertionError(f"Unexpected call_module target: {submod_type.__name__} ({node.target})")
		elif node.op == "call_function":
			if node.target is F.scaled_dot_product_attention:
				if not node.kwargs.get("is_causal", False):
					raise AssertionError(f"Expected is_causal=True on SDPA node, got kwargs={node.kwargs}")
				if node.kwargs.get("dropout_p", 0.0) != 0.0:
					raise AssertionError(f"Expected dropout_p=0.0 on SDPA node, got kwargs={node.kwargs}")
				counts["sdpa"] += 1
				sdpa_node = node
			elif node.target is F.silu:
				counts["silu"] += 1
				silu_node = node
			elif node.target is operator.mul:
				counts["mul"] += 1
				mul_node = node
			elif node.target is operator.add:
				counts["add"] += 1
				add_nodes.append(node)
			else:
				raise AssertionError(f"Unexpected call_function target: {node.target}")
		elif node.op == "call_method":
			if node.target in ("reshape", "transpose", "contiguous"):
				counts[str(node.target)] += 1
			else:
				raise AssertionError(f"Unexpected call_method target: .{node.target}()")
		else:
			raise AssertionError(f"Unexpected FX node op '{node.op}' (target={node.target})")

		# 除 output 节点外，所有张量节点必须带静态 FP16 tensor_meta。
		if node.op != "output":
			meta = node.meta.get("tensor_meta")
			if meta is None:
				raise AssertionError(f"Missing tensor_meta on FX node '{node.name}'")
			if meta.dtype != torch.float16:
				raise AssertionError(f"Expected fp16 tensor_meta on '{node.name}', got {meta.dtype}")
			if any(int(d) <= 0 for d in meta.shape):
				raise AssertionError(f"Non-positive dim in tensor_meta on '{node.name}': {tuple(meta.shape)}")

	expected_counts = {
		"placeholder": 1,
		"rms_norm": 2,
		"rope": 2,
		"sdpa": 1,
		"linear": 7,
		"silu": 1,
		"mul": 1,
		"add": 2,
		"reshape": 4,
		"transpose": 4,
		"contiguous": 4,
		"output": 1,
	}
	if dict(counts) != expected_counts:
		raise AssertionError(f"FX node breakdown mismatch:\n  actual={dict(counts)}\n  expected={expected_counts}")

	# 校验首节点输入形状与期望静态形状一致。
	assert placeholder_node is not None and output_node is not None
	assert sdpa_node is not None and silu_node is not None and mul_node is not None
	actual_shape = tuple(int(d) for d in placeholder_node.meta["tensor_meta"].shape)
	if actual_shape != expected_shape:
		raise AssertionError(f"Input shape mismatch: {actual_shape} != {expected_shape}")

	# 关键数据依赖断言：防止 Q/K 互换、RoPE 误作用到 V、残差或输出连错。
	input_norm = mod_nodes["input_norm"]
	post_norm = mod_nodes["post_attention_norm"]
	q_proj = mod_nodes["q_proj"]
	k_proj = mod_nodes["k_proj"]
	v_proj = mod_nodes["v_proj"]
	out_proj = mod_nodes["output_projection"]
	gate_proj = mod_nodes["gate_projection"]
	up_proj = mod_nodes["up_projection"]
	down_proj = mod_nodes["down_projection"]

	if input_norm.args != (placeholder_node,):
		raise AssertionError(f"input_norm must consume placeholder, got {input_norm.args}")
	for name, proj in (("q_proj", q_proj), ("k_proj", k_proj), ("v_proj", v_proj)):
		if proj.args != (input_norm,):
			raise AssertionError(f"{name} must consume input_norm, got {proj.args}")

	q_contig = _follow_method_chain(q_proj, ("reshape", "transpose", "contiguous"))
	k_contig = _follow_method_chain(k_proj, ("reshape", "transpose", "contiguous"))
	v_contig = _follow_method_chain(v_proj, ("reshape", "transpose", "contiguous"))

	rope_by_input = {n.args[0]: n for n in rope_nodes if len(n.args) == 1}
	if set(rope_by_input.keys()) != {q_contig, k_contig}:
		raise AssertionError(
			f"RoPE must apply strictly to Q and K contiguous branches, got {[n.args for n in rope_nodes]}"
		)
	q_rope = rope_by_input[q_contig]
	k_rope = rope_by_input[k_contig]

	if sdpa_node.args != (q_rope, k_rope, v_contig):
		raise AssertionError(
			f"SDPA inputs must be strictly (q_rope, k_rope, v_contig), got {sdpa_node.args}"
		)

	attn_merged = _follow_method_chain(sdpa_node, ("transpose", "contiguous", "reshape"))
	if out_proj.args != (attn_merged,):
		raise AssertionError(f"output_projection must consume merged attention output, got {out_proj.args}")

	first_res, second_res = add_nodes
	if first_res.args != (placeholder_node, out_proj):
		raise AssertionError(f"First residual must add (input, output_projection), got {first_res.args}")
	if post_norm.args != (first_res,):
		raise AssertionError(f"post_attention_norm must consume first residual, got {post_norm.args}")
	if gate_proj.args != (post_norm,) or up_proj.args != (post_norm,):
		raise AssertionError("gate_projection and up_projection must consume post_attention_norm")
	if silu_node.args != (gate_proj,):
		raise AssertionError(f"F.silu must consume gate_projection, got {silu_node.args}")
	if mul_node.args != (silu_node, up_proj):
		raise AssertionError(f"SwiGLU mul must consume (silu, up_projection), got {mul_node.args}")
	if down_proj.args != (mul_node,):
		raise AssertionError(f"down_projection must consume SwiGLU mul, got {down_proj.args}")
	if second_res.args != (first_res, down_proj):
		raise AssertionError(f"Second residual must add (first_residual, down_projection), got {second_res.args}")
	if output_node.args != (second_res,):
		raise AssertionError(f"Graph output must return second residual, got {output_node.args}")

	out_shape = tuple(int(d) for d in second_res.meta["tensor_meta"].shape)
	if out_shape != expected_shape:
		raise AssertionError(f"Output shape mismatch: {out_shape} != {expected_shape}")
	return dict(counts)


def test_rope_validation_and_pos_offset() -> None:
	cases = (
		("odd head_dim", {"head_dim": 63}, ValueError),
		("negative pos_offset", {"head_dim": 64, "pos_offset": -1}, ValueError),
		("non-interleaved", {"head_dim": 64, "interleaved": False}, NotImplementedError),
	)
	for label, kwargs, exc_type in cases:
		try:
			RotaryEmbedding(**kwargs)
		except exc_type:
			print(f"[PASS] RoPE validation rejected {label}")
			continue
		raise AssertionError(f"Expected {exc_type.__name__} for RoPE case '{label}'")

	for device in ("cpu", "cuda"):
		torch.manual_seed(4003)
		x = torch.randn(2, 8, 17, 64, device=device, dtype=torch.float16)
		full_rot = RotaryEmbedding(64, pos_offset=0)(x)[:, :, 3:, :]
		offset_rot = RotaryEmbedding(64, pos_offset=3)(x[:, :, 3:, :])
		assert_bit_exact(f"RoPE pos_offset=3 ({device})", offset_rot, full_rot)
		print(f"[PASS] RoPE pos_offset=3 matches sliced full rotation bit-for-bit ({device})")


def test_reference_parity_and_tracing(ref_cls: type) -> None:
	tol = V4_TOLERANCE_BASELINE["v4_0_ref_parity"]
	if not torch.cuda.is_available():
		raise RuntimeError("CUDA is required for V4.0 GPU baseline verification")

	for device in ("cpu", "cuda"):
		for shape in TEST_SHAPES:
			batch_size, seq_len, _ = shape
			ref = build_ref_block(ref_cls, device=device, randomize_norms=True)
			adapted = AdaptedMiniLlamaBlock.from_torch_transformer_block(
				ref, batch_size=batch_size, seq_len=seq_len
			)
			x = torch.randn(shape, device=device, dtype=torch.float16)

			with torch.no_grad():
				ref_out = ref(x)
				adapted_out = adapted(x)
				gm = trace_fx_module(adapted)
				ShapeProp(gm).propagate(x)
				gm_out = gm(x)

			verify_fx_graph_structure(gm, shape)

			# 验证结构断言能真正拦住 SDPA 的 Q/K 互换。
			sdpa_node = next(n for n in gm.graph.nodes if n.target is F.scaled_dot_product_attention)
			orig_args = sdpa_node.args
			try:
				sdpa_node.args = (orig_args[1], orig_args[0], orig_args[2])
				swapped_caught = False
				try:
					verify_fx_graph_structure(gm, shape)
				except AssertionError:
					swapped_caught = True
				if not swapped_caught:
					raise AssertionError("verify_fx_graph_structure failed to catch swapped SDPA Q/K")
			finally:
				sdpa_node.args = orig_args

			gm_abs, _ = compute_error_metrics(gm_out, adapted_out)
			if gm_abs != 0.0:
				raise AssertionError(
					f"[{device} {shape}] GraphModule vs AdaptedMiniLlamaBlock mismatch: max_abs={gm_abs}"
				)

			max_abs, max_rel = compute_error_metrics(adapted_out, ref_out)
			torch.testing.assert_close(
				adapted_out.float(), ref_out.float(), atol=tol["atol"], rtol=tol["rtol"]
			)
			print(
				f"[PASS] {device:<4s} {str(shape):<14s} nodes=30 gm_diff={gm_abs:.1e} "
				f"ref_max_abs={max_abs:.3e} ref_max_rel={max_rel:.3e} "
				f"(atol={tol['atol']:.1e}, rtol={tol['rtol']:.1e})"
			)


def test_unified_tracer_no_double_trace(ref_cls: type) -> None:
	with tempfile.TemporaryDirectory(prefix="kw_v4_0_") as tmp:
		tmp_dir = pathlib.Path(tmp)

		# 1) 两层 FP16 MLP：直接导出与预追踪 GraphModule 导出应生成逐字节相同的 model.mlir。
		torch.manual_seed(4001)
		mlp = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32)).half().eval()
		mlp_x = torch.randn(8, 64, dtype=torch.float16)
		gm_mlp = trace_fx_module(mlp)
		if trace_fx_module(gm_mlp) is not gm_mlp:
			raise AssertionError("trace_fx_module must return existing GraphModule unchanged")

		mlir_direct, _ = export_fx_to_kw(mlp, mlp_x, tmp_dir / "mlp_direct")
		mlir_pretraced, _ = export_fx_to_kw(gm_mlp, mlp_x, tmp_dir / "mlp_pretraced")
		if mlir_direct.read_bytes() != mlir_pretraced.read_bytes():
			raise AssertionError("Pre-traced MLP export diverged from direct module export")
		print("[PASS] Pre-traced MLP GraphModule matches direct export_fx_to_kw output")

		# 2) Mini-LLaMA Block：将已追踪的 GraphModule 传入 export_fx_to_kw，不能触发二次追踪 TraceError。
		ref = build_ref_block(ref_cls, device="cpu", randomize_norms=True)
		adapted = AdaptedMiniLlamaBlock.from_torch_transformer_block(ref, batch_size=1, seq_len=16)
		x = torch.randn(1, 16, 512, dtype=torch.float16)
		gm_llama = trace_fx_module(adapted)
		if trace_fx_module(gm_llama) is not gm_llama:
			raise AssertionError("trace_fx_module must return existing Mini-LLaMA GraphModule unchanged")

		try:
			export_fx_to_kw(gm_llama, x, tmp_dir / "llama_pretraced")
		except torch.fx.proxy.TraceError as exc:
			raise AssertionError(f"export_fx_to_kw unexpectedly triggered re-tracing: {exc}") from exc
		except NotImplementedError as exc:
			msg = str(exc)
			if "RMSNorm" not in msg:
				raise AssertionError(f"Expected NotImplementedError on RMSNorm, got: {msg}") from exc
			print(f"[PASS] Pre-traced Mini-LLaMA GraphModule bypassed re-trace and stopped at: {msg}")
			return
		raise AssertionError("Expected NotImplementedError for unsupported RMSNorm in V4.0")


def test_reject_custom_module_subclasses() -> None:
	"""P1 回归：预追踪自定义子类必须显式拒绝导出，绝不能按父类静默丢弃覆写语义。"""

	class LinearRelu(nn.Linear):
		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return F.relu(super().forward(x))

	class ReLUPlusOne(nn.ReLU):
		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return super().forward(x) + 1.0

	class ReLUWrite(nn.ReLU):
		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return x.relu_()

	class IdentityNeg(nn.Identity):
		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return -x

	class SiLUPlusOne(nn.SiLU):
		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return super().forward(x) + 1.0

	class SoftmaxNeg(nn.Softmax):
		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return -super().forward(x)

	class RMSNormPlusOne(RMSNorm):
		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return super().forward(x) + 1.0

	with tempfile.TemporaryDirectory(prefix="kw_v4_0_p1_") as tmp:
		tmp_dir = pathlib.Path(tmp)

		# 精确复现审阅反例：单位矩阵权重 + 全 -1 输入，LinearRelu 应被拒绝而非导出成普通 MatMul。
		lin_relu = LinearRelu(64, 64, bias=False).half().eval()
		with torch.no_grad():
			lin_relu.weight.copy_(torch.eye(64, dtype=torch.float16))
		x_neg = torch.full((16, 64), -1.0, dtype=torch.float16)

		subclass_cases = (
			("LinearRelu", nn.Sequential(lin_relu).half().eval(), LinearRelu, x_neg),
			("ReLUPlusOne", nn.Sequential(ReLUPlusOne()).half().eval(), ReLUPlusOne, x_neg),
			("IdentityNeg", nn.Sequential(IdentityNeg()).half().eval(), IdentityNeg, x_neg),
			("SiLUPlusOne", nn.Sequential(SiLUPlusOne()).half().eval(), SiLUPlusOne, x_neg),
			("SoftmaxNeg", nn.Sequential(SoftmaxNeg(dim=-1)).half().eval(), SoftmaxNeg, x_neg),
		)
		for label, mod, cls_type, sample in subclass_cases:
			gm_sub = trace_fx_module(mod, leaf_module_types=(cls_type,))
			try:
				export_fx_to_kw(gm_sub, sample, tmp_dir / label)
			except NotImplementedError as exc:
				if "custom subclass" not in str(exc):
					raise AssertionError(f"[{label}] Unexpected NotImplementedError message: {exc}") from exc
				print(f"[PASS] Rejected pre-traced custom subclass {label}: {exc}")
				continue
			raise AssertionError(f"[{label}] Expected NotImplementedError, but export succeeded silently!")

		# 子类继承的 inplace=False 不能证明 forward 不写输入。拒绝发生在 ShapeProp 之前才安全。
		write_gm = trace_fx_module(nn.Sequential(ReLUWrite()), leaf_module_types=(ReLUWrite,))
		sample = x_neg.clone()
		with TestCase().assertRaisesRegex(NotImplementedError, "custom subclass 'ReLUWrite'"):
			export_fx_to_kw(write_gm, sample, tmp_dir / "write")
		assert_bit_exact("rejected leaf must not mutate sample", sample, x_neg)
		print("[PASS] Rejected mutating custom leaf before executing forward")

		# 验证 KwFXTracer 对自定义叶子模块也采用精确类型匹配。
		tracer = KwFXTracer()
		if tracer.is_leaf_module(RMSNormPlusOne(64), "norm"):
			raise AssertionError("KwFXTracer must not treat RMSNorm subclass as built-in leaf")
		if not tracer.is_leaf_module(RMSNorm(64), "norm"):
			raise AssertionError("KwFXTracer must treat exact RMSNorm as built-in leaf")
		print("[PASS] KwFXTracer enforces exact type matching for RMSNorm leaf")


def test_static_input_shape_contract(ref_cls: type) -> None:
	"""P2 回归：固定 [1, 16, 512] 的适配模型、预追踪图与导出器均必须拦截非法输入形状。"""
	invalid_shapes = (
		(16, 1, 512),  # 等元素总数但会触发静默 reshape 错解释与残差广播
		(16, 512),
		(1, 16, 1),
	)
	with tempfile.TemporaryDirectory(prefix="kw_v4_0_p2_") as tmp:
		tmp_dir = pathlib.Path(tmp)
		for device in ("cpu", "cuda"):
			ref = build_ref_block(ref_cls, device=device, randomize_norms=True)
			adapted = AdaptedMiniLlamaBlock.from_torch_transformer_block(ref, batch_size=1, seq_len=16)
			gm = trace_fx_module(adapted)
			for idx, bad_shape in enumerate(invalid_shapes):
				bad_x = torch.randn(bad_shape, device=device, dtype=torch.float16)
				for label, fn in (
					("adapted(bad_x)", lambda t=bad_x: adapted(t)),
					("gm(bad_x)", lambda t=bad_x: gm(t)),
					("export(adapted, bad_x)", lambda t=bad_x, d=tmp_dir / f"{device}_a_{idx}": export_fx_to_kw(adapted, t, d)),
					("export(gm, bad_x)", lambda t=bad_x, d=tmp_dir / f"{device}_g_{idx}": export_fx_to_kw(gm, t, d)),
				):
					try:
						with torch.no_grad():
							fn()
					except ValueError:
						continue
					raise AssertionError(f"[{device} {bad_shape}] {label} failed to reject invalid static input shape")
				print(f"[PASS] Static input contract rejected {bad_shape} across all 4 paths ({device})")


@torch.no_grad()
def test_nested_static_contract() -> None:
	check = TestCase()
	block = AdaptedMiniLlamaBlock(1, 16).half().eval()
	x = torch.randn(1, 16, 512, dtype=torch.float16)
	bad = x.reshape(16, 1, 512)
	gm = trace_fx_module(block)
	assert_bit_exact("keyword call", gm(hidden_states=x), block(x))
	with check.assertRaisesRegex(ValueError, "Static input contract mismatch"):
		gm(hidden_states=bad)

	wrapped = trace_fx_module(nn.Sequential(block))
	check.assertEqual(len(list(wrapped.graph.nodes)), 30)
	assert_bit_exact("wrapped block", wrapped(x), block(x))
	with check.assertRaisesRegex(ValueError, "Static input contract mismatch"):
		wrapped(bad)
	with tempfile.TemporaryDirectory(prefix="kw_v4_0_nested_") as tmp:
		with check.assertRaisesRegex(ValueError, "Static input contract mismatch"):
			export_fx_to_kw(wrapped, bad, tmp)

	# 前置转置把 [16,1,512] 变成 Block 要求的 [1,16,512]，只检查转置后的值。
	class TransposeFirst(nn.Module):
		def forward(self, data: torch.Tensor) -> torch.Tensor:
			return self.block(hidden_states=data.transpose(0, 1))

	outer = TransposeFirst()
	outer.block = block
	after_transpose = trace_fx_module(outer)
	assert_bit_exact("intermediate contract", after_transpose(bad), outer(bad))
	with check.assertRaisesRegex(ValueError, "Static input contract mismatch"):
		after_transpose(x)

	# 用已支持的 Linear 路径验证检查节点只约束 FX 执行，不改变导出的 KW IR。
	mlp = nn.Sequential(nn.ReLU(), nn.Linear(64, 32)).half().eval()
	sample = torch.randn(8, 64, dtype=torch.float16)
	with tempfile.TemporaryDirectory(prefix="kw_v4_0_guard_") as tmp:
		plain, _ = export_fx_to_kw(mlp, sample, pathlib.Path(tmp) / "plain")
		mlp[1].kw_expected_input_shapes = ((8, 64),)
		guarded = trace_fx_module(mlp)
		with check.assertRaisesRegex(ValueError, "Static input contract mismatch"):
			guarded(sample[:1])
		checked, _ = export_fx_to_kw(guarded, sample, pathlib.Path(tmp) / "checked")
		check.assertEqual(plain.read_bytes(), checked.read_bytes())
	print("[PASS] Keyword calls, wrapped inputs and intermediate shape contracts")


def main() -> None:
	ref_cls = load_operator_engine_ref_class()
	test_rope_validation_and_pos_offset()
	test_reference_parity_and_tracing(ref_cls)
	test_unified_tracer_no_double_trace(ref_cls)
	test_reject_custom_module_subclasses()
	test_static_input_shape_contract(ref_cls)
	test_nested_static_contract()
	print("[ALL PASS] V4.0 reference baseline and unified FX tracer verification succeeded.")


if __name__ == "__main__":
	main()

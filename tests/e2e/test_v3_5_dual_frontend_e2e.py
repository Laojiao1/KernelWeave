#!/usr/bin/env python3
"""KernelWeave V3.5 双前端交叉验证 E2E 测试：FX (model_A.so) vs ONNX (model_B.so) vs ORT vs 独立 C++ kw-run。"""

import json
import pathlib
import re
import subprocess
import sys
import warnings
from unittest import TestCase
from typing import Callable, List, Sequence, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from frontend.kw_builder import KwIRBuilder  # noqa: E402
from frontend.export_fx import export_fx_to_kw  # noqa: E402
from frontend.export_onnx import export_onnx_to_kw  # noqa: E402
from tools.kw_py_runner import KwModelRunner  # noqa: E402


WORK_ROOT = KW_ROOT / "build" / "e2e" / "v3_5_dual_frontend"
KW_RUN = KW_ROOT / "build" / "runtime" / "kw-run"

KW_RT_OP_RE = re.compile(
	r"\bkw_rt\.(gemm|bias_add|relu|cast|bias_relu|bias_relu_cast|silu|mul|add|silu_mul|softmax)\b"
)
KW_RT_CAND_RE = re.compile(r'candidate\s*=\s*"([^"]+)"')


class SwiGLUFFNResidual(nn.Module):
	def __init__(self, dim: int, hidden_dim: int) -> None:
		super().__init__()
		self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
		self.w_up = nn.Linear(dim, hidden_dim, bias=False)
		self.w_down = nn.Linear(hidden_dim, dim, bias=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return x + self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class LinearSoftmaxModel(nn.Module):
	def __init__(self, in_dim: int, out_dim: int) -> None:
		super().__init__()
		self.fc = nn.Linear(in_dim, out_dim, bias=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return F.softmax(self.fc(x), dim=-1)


def compile_with_kwc(
	mlir_path: pathlib.Path,
	weights_raw_dir: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
) -> Tuple[dict, str]:
	cmd = [
		"/bin/bash",
		str(KW_ROOT / "scripts" / "01_env.sh"),
		"python3",
		str(KW_ROOT / "tools" / "kwc.py"),
		str(mlir_path),
		"--weights-dir", str(weights_raw_dir),
		"--out-dir", str(pkg_dir),
		"--dump-ir-dir", str(ir_dir),
		"--prepack",
		"--fuse-bias-relu",
		"--fuse-silu-mul",
		"--no-fuse-bias-relu-cast",
		"--plan-memory-mode=reuse",
		"--gemm-policy=work",
	]
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"kwc.py failed (rc={proc.returncode}): {' '.join(cmd)}\n"
			f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)
	manifest = json.loads((pkg_dir / "weights.json").read_text(encoding="utf-8"))
	kw_rt_text = (ir_dir / f"{mlir_path.stem}.kw_rt.mlir").read_text(encoding="utf-8")
	return manifest, kw_rt_text


def export_torch_to_onnx(
	model: nn.Module,
	example_input: torch.Tensor,
	onnx_path: pathlib.Path,
	do_constant_folding: bool,
) -> None:
	onnx_path.parent.mkdir(parents=True, exist_ok=True)
	# PyTorch 2.11 默认 dynamo=True（依赖 onnxscript），显式走 legacy opset 17 路径。
	with warnings.catch_warnings():
		warnings.simplefilter("ignore", DeprecationWarning)
		torch.onnx.export(
			model.cpu().eval(),
			(example_input.cpu(),),
			str(onnx_path),
			opset_version=17,
			dynamo=False,
			do_constant_folding=do_constant_folding,
		)


def run_ort_reference(onnx_path: pathlib.Path, x_np: np.ndarray) -> np.ndarray:
	sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
	if len(sess.get_inputs()) != 1 or len(sess.get_outputs()) != 1:
		raise AssertionError("Single-input/single-output reference expected")
	in_name = sess.get_inputs()[0].name
	return sess.run(None, {in_name: x_np})[0]


def run_cpp_kw_run(
	pkg_dir: pathlib.Path,
	x_tensor: torch.Tensor,
	out_shape: Sequence[int],
	out_torch_dtype: torch.dtype,
	use_graph: bool,
	tmp_dir: pathlib.Path,
) -> torch.Tensor:
	manifest = json.loads((pkg_dir / "weights.json").read_text(encoding="utf-8"))
	for specs, shape, dtype in (
		(manifest["inputs"], x_tensor.shape, x_tensor.dtype),
		(manifest["outputs"], out_shape, out_torch_dtype),
	):
		dt = {torch.float16: "f16", torch.float32: "f32"}[dtype]
		if len(specs) != 1 or specs[0]["shape"] != list(shape) or specs[0]["dtype"] != dt:
			raise AssertionError(f"Unexpected manifest for {pkg_dir}: {specs}, expected {shape} {dt}")
	in_bin = tmp_dir / "in.bin"
	out_bin = tmp_dir / ("out_graph.bin" if use_graph else "out_eager.bin")
	in_bin.write_bytes(x_tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())

	cmd = [
		str(KW_RUN),
		"--model-dir", str(pkg_dir),
		"--input", str(in_bin),
		"--output", str(out_bin),
		"--warmup", "2",
		"--iters", "5",
		"--rounds", "1",
	]
	if use_graph:
		cmd.append("--cuda-graph")
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"kw-run failed (graph={use_graph}, rc={proc.returncode}):\n"
			f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)

	raw = out_bin.read_bytes()
	elem_bytes = 2 if out_torch_dtype == torch.float16 else 4
	expected_bytes = elem_bytes
	for d in out_shape:
		expected_bytes *= int(d)
	if len(raw) != expected_bytes:
		raise AssertionError(f"kw-run output size mismatch: got {len(raw)}, expected {expected_bytes}")
	return torch.frombuffer(bytearray(raw), dtype=out_torch_dtype).reshape(*out_shape).clone()


def assert_bit_exact(label: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
	a = actual.detach().contiguous().cpu()
	e = expected.detach().contiguous().cpu()
	if a.shape != e.shape or a.dtype != e.dtype:
		raise AssertionError(f"{label}: metadata mismatch {a.shape}/{a.dtype} vs {e.shape}/{e.dtype}")
	if not torch.isfinite(a.float()).all() or not torch.isfinite(e.float()).all():
		raise AssertionError(f"[FAIL] {label}: non-finite values detected")
	if a.view(torch.uint8).numpy().tobytes() != e.view(torch.uint8).numpy().tobytes():
		max_abs = float((a.float() - e.float()).abs().max().item())
		raise AssertionError(f"[FAIL] {label}: raw bytes mismatch (max_abs_err={max_abs:.3e})")
	print(f"[PASS] {label:<56s} bit-exact")


def assert_allclose(
	label: str,
	actual: torch.Tensor,
	expected: np.ndarray,
	atol: float,
	rtol: float,
	*,
	kw_dtype: torch.dtype,
	ort_dtype: np.dtype,
	softmax: bool = False,
) -> None:
	if tuple(actual.shape) != expected.shape or actual.dtype != kw_dtype or expected.dtype != ort_dtype:
		raise AssertionError(f"{label}: metadata mismatch KW {actual.shape}/{actual.dtype}, "
			f"ORT {expected.shape}/{expected.dtype}, expected dtypes {kw_dtype}/{ort_dtype}")
	a = actual.detach().float().cpu()
	if softmax:
		if (a < 0).any() or (a.sum(dim=-1) - 1).abs().max().item() > 1e-5:
			raise AssertionError(f"{label}: invalid Softmax probabilities")
	e = torch.from_numpy(expected.astype(np.float32))
	if not torch.isfinite(a).all() or not torch.isfinite(e).all():
		raise AssertionError(f"[FAIL] {label}: non-finite values detected")
	max_abs = float((a - e).abs().max().item())
	if not torch.allclose(a, e, atol=atol, rtol=rtol):
		raise AssertionError(
			f"[FAIL] {label}: max_abs_err={max_abs:.3e} exceeds (atol={atol:.1e}, rtol={rtol:.1e})"
		)
	print(f"[PASS] {label:<56s} max_abs_err={max_abs:.3e}")


def normalize_rt_weights(ir: str, manifest: dict) -> str:
	"""只消除前端符号拼写差异，保留权重槽号、SSA 依赖、布局和 Workspace 偏移。"""
	slots = {w["name"]: i for i, w in enumerate(manifest["weights"])}
	return re.sub(r'name = "([^"]+)"', lambda m: f'name = "slot{slots[m[1]]}"', ir)


def run_dual_frontend_case(
	name: str,
	factory: Callable[[], nn.Module],
	in_shape: Tuple[int, ...],
	dtype: torch.dtype,
	seed: int,
	do_constant_folding: bool,
	expected_ws: int = -1,
	expected_cands: Sequence[str] = (),
) -> None:
	# 先设种子再构造模型，确保 FX 与 ONNX 共享完全一致的权重与输入。
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	model = factory().to(dtype=dtype).eval()
	with torch.no_grad():
		for p in model.parameters():
			p.mul_(0.25)

	torch.manual_seed(seed + 100)
	torch.cuda.manual_seed_all(seed + 100)
	x_cpu = (torch.randn(*in_shape, dtype=dtype) * 0.25).contiguous()
	x_cuda = x_cpu.cuda()

	case_dir = WORK_ROOT / name
	# 路径 A：PyTorch -> export_fx -> kwc.py -> model_A.so
	fx_mlir, fx_raw = export_fx_to_kw(model, x_cpu, case_dir / "fx_out")
	m_fx, rt_fx = compile_with_kwc(fx_mlir, fx_raw, case_dir / "pkg_fx", case_dir / "ir_fx")

	# 路径 B：PyTorch -> torch.onnx.export -> export_onnx -> kwc.py -> model_B.so
	onnx_path = case_dir / "model.onnx"
	export_torch_to_onnx(model, x_cpu, onnx_path, do_constant_folding=do_constant_folding)

	# FX 和 ONNX 是同一模型的两条独立前端，onnx_path 是 PyTorch 导出与 KW 导入之间的交界点
	ox_mlir, ox_raw = export_onnx_to_kw(onnx_path, case_dir / "onnx_out")
	m_ox, rt_ox = compile_with_kwc(ox_mlir, ox_raw, case_dir / "pkg_onnx", case_dir / "ir_onnx")

	if m_fx["inputs"] != m_ox["inputs"] or m_fx["outputs"] != m_ox["outputs"]:
		raise AssertionError(f"[{name}] input/output manifest mismatch")
	if normalize_rt_weights(rt_fx, m_fx) != normalize_rt_weights(rt_ox, m_ox):
		raise AssertionError(f"[{name}] kw_rt bindings or attributes differ")
	if (case_dir / "pkg_fx/weights.bin").read_bytes() != (case_dir / "pkg_onnx/weights.bin").read_bytes():
		raise AssertionError(f"[{name}] packed weights differ")
	if isinstance(model, SwiGLUFFNResidual):
		g = onnx.load(onnx_path).graph
		num_transposes = sum(n.op_type == "Transpose" for n in g.node)
		layout = "KN" if do_constant_folding else "NK"
		raw_ir = ox_mlir.read_text(encoding="utf-8")
		packed_ir = (case_dir / "ir_onnx/model.kw.mlir").read_text(encoding="utf-8")
		if (num_transposes != (0 if do_constant_folding else 3)
			or raw_ir.count(f'layout = "{layout}"') != 3
			or raw_ir.count(f'transpose_b = {str(not do_constant_folding).lower()}') != 3
			or packed_ir.count('transform = "transpose_2d"') != num_transposes
			or [w["layout"] for w in m_ox["weights"]] != ["KN"] * 3):
			raise AssertionError(f"[{name}] unexpected Transpose or prepack path")

	# 校验两套前端经过中后端优化后得到的 kw_rt 算子序列、候选与 Workspace 完全一致。
	ops_fx, ops_ox = KW_RT_OP_RE.findall(rt_fx), KW_RT_OP_RE.findall(rt_ox)
	cands_fx, cands_ox = KW_RT_CAND_RE.findall(rt_fx), KW_RT_CAND_RE.findall(rt_ox)
	assert ops_fx == ops_ox, f"[{name}] kw_rt ops mismatch: fx={ops_fx} vs onnx={ops_ox}"
	assert cands_fx == cands_ox, f"[{name}] GEMM candidates mismatch: fx={cands_fx} vs onnx={cands_ox}"
	assert m_fx["workspace_bytes"] == m_ox["workspace_bytes"], (
		f"[{name}] workspace mismatch: fx={m_fx['workspace_bytes']} vs onnx={m_ox['workspace_bytes']}"
	)
	assert m_fx["dynamic_allocs"] == 0 and m_ox["dynamic_allocs"] == 0
	if expected_ws >= 0:
		assert m_ox["workspace_bytes"] == expected_ws, (
			f"[{name}] expected ws={expected_ws}, got {m_ox['workspace_bytes']}"
		)
	if expected_cands:
		assert cands_ox == list(expected_cands), (
			f"[{name}] expected candidates={list(expected_cands)}, got {cands_ox}"
		)

	out_fx = KwModelRunner(case_dir / "pkg_fx", device="cuda").run(x_cuda)
	out_ox = KwModelRunner(case_dir / "pkg_onnx", device="cuda").run(x_cuda)
	assert_bit_exact(f"{name} model_B(ONNX) vs model_A(FX)", out_ox, out_fx)

	# 与 ONNX Runtime 参考对拍（FP16 允许框架间 FP32/FP16 中间舍入差异）。
	ort_ref = run_ort_reference(onnx_path, x_cpu.numpy())
	is_softmax = isinstance(model, LinearSoftmaxModel)
	atol, rtol = (5e-3, 2e-3) if dtype == torch.float16 else (1e-4, 1e-4)
	ref_args = dict(atol=1e-5 if is_softmax else atol, rtol=rtol,
		kw_dtype=torch.float32, ort_dtype=x_cpu.numpy().dtype, softmax=is_softmax)
	assert_allclose(f"{name} model_B(ONNX) vs ORT", out_ox, ort_ref, **ref_args)
	if is_softmax:
		for broken in (torch.zeros_like(out_ox), torch.full_like(out_ox, 1 / out_ox.shape[-1])):
			with TestCase().assertRaises(AssertionError):
				assert_allclose(f"{name} injected error", broken, ort_ref, **ref_args)

	# 脱离 Python/PyTorch/ORT，用纯 C++ kw-run 验证 eager 与 CUDA Graph。
	out_shape = tuple(out_ox.shape)
	cpp_eager = run_cpp_kw_run(case_dir / "pkg_onnx", x_cpu, out_shape, out_ox.dtype, False, case_dir)
	cpp_graph = run_cpp_kw_run(case_dir / "pkg_onnx", x_cpu, out_shape, out_ox.dtype, True, case_dir)
	assert_bit_exact(f"{name} kw-run(eager) vs py_runner(ONNX)", cpp_eager, out_ox)
	assert_bit_exact(f"{name} kw-run(graph) vs kw-run(eager)", cpp_graph, cpp_eager)


def test_dual_frontend_models() -> None:
	run_dual_frontend_case(
		"fp16_mlp_128",
		lambda: nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 64)),
		(128, 128), torch.float16, 3501, do_constant_folding=True,
		expected_ws=262144,
	)
	run_dual_frontend_case(
		"fp16_mlp_odd",
		lambda: nn.Sequential(nn.Linear(131, 259), nn.ReLU(), nn.Linear(259, 67)),
		(37, 131), torch.float16, 3502, do_constant_folding=True,
		expected_cands=["wmma_64_general", "tiled"],
	)
	run_dual_frontend_case(
		"fp16_swiglu_folded_kn",
		lambda: SwiGLUFFNResidual(128, 256),
		(128, 128), torch.float16, 3503, do_constant_folding=True,
		expected_ws=393216,
	)
	run_dual_frontend_case(
		"fp16_swiglu_const_transpose_nk",
		lambda: SwiGLUFFNResidual(128, 256),
		(128, 128), torch.float16, 3503, do_constant_folding=False,
		expected_ws=393216,
	)
	run_dual_frontend_case(
		"fp16_linear_softmax_online",
		lambda: LinearSoftmaxModel(128, 2048),
		(32, 128), torch.float16, 3504, do_constant_folding=True,
	)
	run_dual_frontend_case(
		"fp16_linear_softmax_block",
		lambda: LinearSoftmaxModel(128, 259),
		(37, 128), torch.float16, 3505, do_constant_folding=True,
	)
	run_dual_frontend_case(
		"fp32_mlp_64",
		lambda: nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32)),
		(32, 64), torch.float32, 3506, do_constant_folding=True,
	)


def test_handcrafted_onnx_semantics() -> None:
	rng = np.random.RandomState(3510)

	# 1) Gemm(transB=0) -> Relu -> Cast(f16) -> MatMul(KN) -> 交换律 Add(1D_bias, act) -> Cast(f16)
	d1 = WORK_ROOT / "onnx_gemm_transb0_add_bias_cast"
	d1.mkdir(parents=True, exist_ok=True)
	w1 = (rng.randn(32, 64) * 0.2).astype(np.float16)
	b1 = (rng.randn(64) * 0.1).astype(np.float16)
	w2 = (rng.randn(64, 16) * 0.2).astype(np.float16)
	b2 = (rng.randn(16) * 0.1).astype(np.float16)
	x1 = (rng.randn(16, 32) * 0.25).astype(np.float16)
	g1 = helper.make_graph(
		[
			helper.make_node("Gemm", ["x", "w1", "b1"], ["h0"], transB=0),
			helper.make_node("Relu", ["h0"], ["h1"]),
			helper.make_node("Cast", ["h1"], ["h1_f16"], to=TensorProto.FLOAT16),
			helper.make_node("MatMul", ["h1_f16", "w2"], ["mm2"]),
			helper.make_node("Add", ["b2", "mm2"], ["y_f32"]),
			helper.make_node("Cast", ["y_f32"], ["y"], to=TensorProto.FLOAT16),
		],
		"gemm_transb0_comm_bias",
		[helper.make_tensor_value_info("x", TensorProto.FLOAT16, [16, 32])],
		[helper.make_tensor_value_info("y", TensorProto.FLOAT16, [16, 16])],
		[
			numpy_helper.from_array(w1, "w1"),
			numpy_helper.from_array(b1, "b1"),
			numpy_helper.from_array(w2, "w2"),
			numpy_helper.from_array(b2, "b2"),
		],
	)
	p1 = d1 / "model.onnx"
	onnx.save(helper.make_model(g1, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(p1))
	mlir1, raw1 = export_onnx_to_kw(p1, d1 / "onnx_out")
	txt1 = mlir1.read_text(encoding="utf-8")
	assert txt1.count("transpose_b = false") == 2 and txt1.count("kw.bias_add") == 2
	assert txt1.count("kw.cast ") == 2
	compile_with_kwc(mlir1, raw1, d1 / "pkg", d1 / "ir")
	ort1 = run_ort_reference(p1, x1)
	x1_t = torch.from_numpy(x1)
	out1_e = run_cpp_kw_run(d1 / "pkg", x1_t, (16, 16), torch.float16, False, d1)
	out1_g = run_cpp_kw_run(d1 / "pkg", x1_t, (16, 16), torch.float16, True, d1)
	assert_allclose("onnx_gemm_transb0_add_bias_cast kw-run vs ORT", out1_e, ort1, atol=5e-3, rtol=2e-3,
		kw_dtype=torch.float16, ort_dtype=np.float16)
	assert_bit_exact("onnx_gemm_transb0_add_bias_cast graph vs eager", out1_g, out1_e)

	# 2) 双重转置抵消：Transpose(W_kn, [1,0]) -> Gemm(transB=1) 应合并为 KN / transpose_b=false
	d2 = WORK_ROOT / "onnx_double_transpose_cancel"
	d2.mkdir(parents=True, exist_ok=True)
	w_kn = (rng.randn(32, 48) * 0.2).astype(np.float16)
	b_kn = (rng.randn(48) * 0.1).astype(np.float16)
	x2 = (rng.randn(16, 32) * 0.25).astype(np.float16)
	g2 = helper.make_graph(
		[
			helper.make_node("Transpose", ["w_kn"], ["w_nk"], perm=[1, 0]),
			helper.make_node("Gemm", ["x", "w_nk", "b_kn"], ["y"], transB=1),
		],
		"double_transpose_cancel",
		[helper.make_tensor_value_info("x", TensorProto.FLOAT16, [16, 32])],
		[helper.make_tensor_value_info("y", TensorProto.FLOAT16, [16, 48])],
		[numpy_helper.from_array(w_kn, "w_kn"), numpy_helper.from_array(b_kn, "b_kn")],
	)
	p2 = d2 / "model.onnx"
	onnx.save(helper.make_model(g2, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(p2))
	mlir2, raw2 = export_onnx_to_kw(p2, d2 / "onnx_out")
	txt2 = mlir2.read_text(encoding="utf-8")
	assert 'layout = "KN"' in txt2 and "transpose_b = false" in txt2
	compile_with_kwc(mlir2, raw2, d2 / "pkg", d2 / "ir")
	ort2 = run_ort_reference(p2, x2)
	x2_t = torch.from_numpy(x2)
	out2_e = run_cpp_kw_run(d2 / "pkg", x2_t, (16, 48), torch.float32, False, d2)
	out2_g = run_cpp_kw_run(d2 / "pkg", x2_t, (16, 48), torch.float32, True, d2)
	assert_allclose("onnx_double_transpose_cancel kw-run vs ORT", out2_e, ort2, atol=5e-3, rtol=2e-3,
		kw_dtype=torch.float32, ort_dtype=np.float16)
	assert_bit_exact("onnx_double_transpose_cancel graph vs eager", out2_g, out2_e)


def test_onnx_negative_guards() -> None:
	neg_dir = WORK_ROOT / "neg_guards"
	neg_dir.mkdir(parents=True, exist_ok=True)

	def save_and_expect(label: str, model: onnx.ModelProto, exc_type: type) -> None:
		p = neg_dir / f"{label}.onnx"
		onnx.save(model, str(p))
		try:
			export_onnx_to_kw(p, neg_dir / f"{label}_out")
			raise AssertionError(f"Expected {exc_type.__name__} for negative case '{label}'")
		except exc_type:
			print(f"[PASS] onnx_reject_{label}")

	def mk(nodes, inputs, outputs, inits=(), opset=17):
		g = helper.make_graph(nodes, "neg", inputs, outputs, list(inits))
		return helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)

	f32_4x8 = helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 8])
	y_4x8 = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 8])

	# 1. 独立 Sigmoid
	save_and_expect("standalone_sigmoid", mk([helper.make_node("Sigmoid", ["x"], ["y"])], [f32_4x8], [y_4x8]), NotImplementedError)
	# 2. 多消费者 Sigmoid
	save_and_expect(
		"multi_use_sigmoid",
		mk(
			[
				helper.make_node("Sigmoid", ["x"], ["sig"]),
				helper.make_node("Mul", ["x", "sig"], ["m"]),
				helper.make_node("Add", ["sig", "x"], ["a"]),
			],
			[f32_4x8],
			[helper.make_tensor_value_info("m", TensorProto.FLOAT, [4, 8]), helper.make_tensor_value_info("a", TensorProto.FLOAT, [4, 8])],
		),
		NotImplementedError,
	)
	# 3. 非同源 Sigmoid(x) * y
	save_and_expect(
		"mismatched_sigmoid_mul",
		mk(
			[
				helper.make_node("Sigmoid", ["x"], ["sig"]),
				helper.make_node("Mul", ["sig", "z"], ["y"]),
			],
			[f32_4x8, helper.make_tensor_value_info("z", TensorProto.FLOAT, [4, 8])],
			[y_4x8],
		),
		NotImplementedError,
	)
	# 4. 错误 opset
	save_and_expect("opset_16", mk([helper.make_node("Relu", ["x"], ["y"])], [f32_4x8], [y_4x8], opset=16), ValueError)
	# 5. 动态 shape
	save_and_expect(
		"dynamic_shape",
		mk(
			[helper.make_node("Relu", ["x"], ["y"])],
			[helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 8])],
			[helper.make_tensor_value_info("y", TensorProto.FLOAT, ["B", 8])],
		),
		ValueError,
	)
	# 6. 广播 Add
	save_and_expect(
		"broadcast_add",
		mk(
			[helper.make_node("Add", ["x", "z"], ["y"])],
			[f32_4x8, helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 8])],
			[y_4x8],
		),
		ValueError,
	)
	# 7. 未支持算子 Conv
	conv_w = numpy_helper.from_array(np.zeros((4, 3, 3, 3), dtype=np.float32), "cw")
	save_and_expect(
		"unsupported_conv",
		mk(
			[helper.make_node("Conv", ["x", "cw"], ["y"])],
			[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
			[helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 6, 6])],
			inits=[conv_w],
		),
		NotImplementedError,
	)
	# 8. Softmax axis=0
	save_and_expect("softmax_axis0", mk([helper.make_node("Softmax", ["x"], ["y"], axis=0)], [f32_4x8], [y_4x8]), ValueError)
	# 9. 运行期激活 Transpose
	save_and_expect(
		"runtime_transpose",
		mk(
			[helper.make_node("Transpose", ["x"], ["y"], perm=[1, 0])],
			[f32_4x8],
			[helper.make_tensor_value_info("y", TensorProto.FLOAT, [8, 4])],
		),
		NotImplementedError,
	)
	# 10. 不支持的 float64
	save_and_expect(
		"float64",
		mk(
			[helper.make_node("Relu", ["x"], ["y"])],
			[helper.make_tensor_value_info("x", TensorProto.DOUBLE, [4, 8])],
			[helper.make_tensor_value_info("y", TensorProto.DOUBLE, [4, 8])],
		),
		ValueError,
	)


def make_small_graph(name, nodes, inputs, outputs, weights=None, opset=17):
	d = WORK_ROOT / name
	d.mkdir(parents=True, exist_ok=True)
	inits = [numpy_helper.from_array(a, key) for key, a in (weights or {}).items()]
	graph = helper.make_graph(nodes, name, inputs, outputs, inits)
	onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8),
		str(d / "model.onnx"))
	return d


def run_small_case(d, paths, x, ref):
	manifest, rt = compile_with_kwc(*paths, d / "pkg", d / "ir")
	out = run_cpp_kw_run(d / "pkg", x, ref.shape, ref.dtype, False, d)
	assert_bit_exact(d.name, out, ref)
	return manifest, rt


def test_weight_identity() -> None:
	class Pair(nn.Module):
		def __init__(self, shared):
			super().__init__()
			self.a = nn.Module()
			self.a.b = nn.Linear(2, 2, bias=False)
			self.a_b = nn.Linear(2, 2, bias=False)
			self.a.b.weight = nn.Parameter(torch.eye(2))
			self.a_b.weight = nn.Parameter(2 * torch.eye(2))
			if shared:
				self.a_b.weight = self.a.b.weight
			self.shared = shared

		def forward(self, x):
			y = self.a.b(x) + self.a_b(x)
			return y + F.linear(x, self.a.b.weight) if self.shared else y

	x = torch.tensor([[1., 3.]])
	for shared in (False, True):
		d = WORK_ROOT / ("fx_shared" if shared else "fx_collision")
		model = Pair(shared)
		paths = export_fx_to_kw(model, x, d)
		manifest, _ = run_small_case(d, paths, x, model(x))
		assert len(manifest["weights"]) == (1 if shared else 2)
		assert paths[0].read_text().count("kw.weight @") == len(manifest["weights"])

	class FunctionalPair(Pair):
		def forward(self, x):
			return F.linear(x, self.a.b.weight) + F.linear(x, self.a_b.weight)

	d = WORK_ROOT / "fx_attr_collision"
	model = FunctionalPair(False)
	run_small_case(d, export_fx_to_kw(model, x, d), x, 3 * x)

	# 两个 MLIR 符号只差大小写，原始文件在 Windows 挂载目录也必须独立。
	node, vi = helper.make_node, helper.make_tensor_value_info
	d = make_small_graph("onnx_case_collision", [
		node("MatMul", ["x", "A"], ["u"]), node("MatMul", ["x", "a"], ["v"]),
		node("Add", ["u", "v"], ["y"])],
		[vi("x", TensorProto.FLOAT, [1, 2])], [vi("y", TensorProto.FLOAT, [1, 2])],
		{"A": np.eye(2, dtype=np.float32), "a": 2 * np.eye(2, dtype=np.float32)})
	paths = export_onnx_to_kw(d / "model.onnx", d)
	sources = re.findall(r'source = "([^"]+)"', paths[0].read_text())
	assert len({s.casefold() for s in sources}) == 2
	run_small_case(d, paths, x, 3 * x)
	builder = KwIRBuilder(d / "guard")
	builder.declare_weight("w", np.eye(2), "f32", "KN")
	with TestCase().assertRaisesRegex(ValueError, "Conflicting weight contents"):
		builder.declare_weight("w", 2 * np.eye(2), "f32", "KN")


def test_precision_boundaries() -> None:
	class ExplicitFloat(nn.Module):
		def __init__(self):
			super().__init__()
			self.fc = nn.Linear(2, 1, bias=False)
			self.fc.weight = nn.Parameter(torch.tensor([[2048., 1.]], dtype=torch.float16))

		def forward(self, x):
			return self.fc(x).float()

	x = torch.ones(1, 2, dtype=torch.float16)
	model = ExplicitFloat()
	ref = model(x)
	assert ref.item() == 2048
	d = WORK_ROOT / "fx_explicit_float"
	run_small_case(d, export_fx_to_kw(model, x, d), x, ref)
	d = WORK_ROOT / "onnx_explicit_float"
	export_torch_to_onnx(model, x, d / "model.onnx", True)
	run_small_case(d, export_onnx_to_kw(d / "model.onnx", d), x, ref)

	node, vi = helper.make_node, helper.make_tensor_value_info
	f16, f32 = TensorProto.FLOAT16, TensorProto.FLOAT
	mm = node("MatMul", ["x", "w"], ["m"])
	w = {"w": np.array([[2048], [1]], np.float16)}
	inp = [vi("x", f16, [1, 2])]
	d = make_small_graph("onnx_round_subtract", [mm, node("Cast", ["m"], ["a"], to=f32),
		node("Add", ["a", "b"], ["y"])], inp, [vi("y", f32, [1, 1])],
		{**w, "b": np.array([-2048], np.float32)})
	p = d / "model.onnx"
	# ORT CPU 可能提升整个子图的精度，这一项按源图逐节点舍入验证。
	strict = ReferenceEvaluator(str(p)).run(None, {"x": x.numpy()})[0]
	assert strict.item() == 0
	_, rt = run_small_case(d, export_onnx_to_kw(p, d), x, torch.from_numpy(strict))
	assert rt.count("kw_rt.cast ") == 2

	# 同一 MatMul 供两个输出使用，仅显式 Cast 的分支应舍入。
	d = make_small_graph("onnx_cast_branch", [mm, node("Cast", ["m"], ["a"], to=f32)],
		inp, [vi("m", f16, [1, 1]), vi("a", f32, [1, 1])], w)
	compile_with_kwc(*export_onnx_to_kw(d / "model.onnx", d), d / "pkg", d / "ir")
	raw, rounded = KwModelRunner(d / "pkg", device="cuda").run(x.cuda())
	assert_bit_exact("natural output on sibling branch", raw, torch.tensor([[2049.]]))
	assert_bit_exact("explicit cast on sibling branch", rounded, ref)

	d = make_small_graph("onnx_activation_matmul", [node("Relu", ["x"], ["a"]),
		node("MatMul", ["a", "z"], ["y"])], inp + [vi("z", f16, [2, 1])],
		[vi("y", f16, [1, 1])])
	compile_with_kwc(*export_onnx_to_kw(d / "model.onnx", d, output_dtype="f16"), d / "pkg", d / "ir")
	out = KwModelRunner(d / "pkg", device="cuda").run([x.cuda(), torch.from_numpy(w["w"]).cuda()])
	assert_bit_exact("activation matmul with output override", out, ref.half())


def test_fx_overloads_and_guards() -> None:
	class Apply(nn.Module):
		def __init__(self, fn):
			super().__init__()
			self.fn = fn

		def forward(self, x):
			return self.fn(x)

	x = torch.tensor([[2049., 3.]])
	d = WORK_ROOT / "fx_to_other"
	run_small_case(d, export_fx_to_kw(Apply(lambda a: a.to(a.half()).float()), x, d), x, x.half().float())
	logits = torch.tensor([[-4., 0., 3.]], dtype=torch.float16)
	for i, fn in enumerate((lambda a: a.softmax(-1, torch.float32),
		lambda a: torch.softmax(a, -1, torch.float32), lambda a: F.softmax(a, -1, dtype=torch.float32))):
		d = WORK_ROOT / f"fx_softmax_dtype_{i}"
		paths = export_fx_to_kw(Apply(fn), logits, d)
		compile_with_kwc(*paths, d / "pkg", d / "ir")
		out = run_cpp_kw_run(d / "pkg", logits, logits.shape, torch.float32, False, d)
		torch.testing.assert_close(out, logits.float().softmax(-1), atol=1e-6, rtol=1e-5)

	for fn in (lambda a: a.relu_() + a, nn.ReLU(inplace=True), nn.SiLU(inplace=True),
		lambda a: F.relu(a, inplace=True), lambda a: F.silu(a, True)):
		sample = logits.clone()
		with TestCase().assertRaisesRegex(NotImplementedError, "In-place"):
			export_fx_to_kw(Apply(fn), sample, WORK_ROOT / "neg_mutation")
		assert torch.equal(sample, logits)
	print("[PASS] FX Softmax dtype overloads and mutation guards")


def test_onnx_semantic_edges() -> None:
	node, vi = helper.make_node, helper.make_tensor_value_info
	f32 = TensorProto.FLOAT
	inputs = [vi("x", f32, [1, 2])]
	outputs = [vi("y", f32, [1, 2])]
	x = torch.tensor([[1., 3.]])
	w = {"w": np.array([[1., 2.], [3., 4.]], np.float32)}
	for name, nodes in (
		("gemm_default", [node("Gemm", ["x", "w"], ["y"])]),
		("transpose_twice", [node("Transpose", ["w"], ["t"]), node("Transpose", ["t"], ["u"]),
			node("MatMul", ["x", "u"], ["y"])]),
	):
		d = make_small_graph(name, nodes, inputs, outputs, w)
		run_small_case(d, export_onnx_to_kw(d / "model.onnx", d), x, torch.tensor([[10., 14.]]))

	sig = node("Sigmoid", ["x"], ["s"])
	for i, args in enumerate((["s", "x"], ["x", "s"])):
		nodes = [sig, node("Mul", args, ["y"])]
		d = make_small_graph(f"silu_order_{i}", nodes, inputs, outputs)
		paths = export_onnx_to_kw(d / "model.onnx", d)
		assert paths[0].read_text().count("kw.silu ") == 1
		compile_with_kwc(*paths, d / "pkg", d / "ir")
		out = run_cpp_kw_run(d / "pkg", x, x.shape, x.dtype, False, d)
		torch.testing.assert_close(out, F.silu(x))
	d = make_small_graph("neg_sig_output", nodes, inputs, outputs + [vi("s", f32, [1, 2])])
	with TestCase().assertRaisesRegex(NotImplementedError, "Sigmoid"):
		export_onnx_to_kw(d / "model.onnx", d)

	d = make_small_graph("neg_opset_override", [node("Softmax", ["x"], ["y"])], inputs, outputs, opset=11)
	with TestCase().assertRaisesRegex(ValueError, "target_opset=17"):
		export_onnx_to_kw(d / "model.onnx", d, target_opset=11)
	for attr, val in (("transB", 2), ("alpha", 2.), ("beta", 2.)):
		d = make_small_graph("neg_" + attr, [node("Gemm", ["x", "w", "b"], ["y"], **{attr: val})],
			inputs, outputs, {**w, "b": np.zeros(2, np.float32)})
		with TestCase().assertRaisesRegex(ValueError, attr):
			export_onnx_to_kw(d / "model.onnx", d)
	d = make_small_graph("neg_transA", [node("Gemm", ["x", "w"], ["y"], transA=1)],
		[vi("x", f32, [2, 1])], outputs, w)
	with TestCase().assertRaisesRegex(ValueError, "transA"):
		export_onnx_to_kw(d / "model.onnx", d)
	d = make_small_graph("neg_mixed_layout", [node("MatMul", ["x", "w"], ["u"]),
		node("Gemm", ["u", "w"], ["y"], transB=1)], inputs, outputs, w)
	with TestCase().assertRaisesRegex(NotImplementedError, "multiple layouts"):
		export_onnx_to_kw(d / "model.onnx", d)
	print("[PASS] ONNX SiLU orders, graph-output protection, opset, Gemm and layout guards")


def test_comparison_guards() -> None:
	with TestCase().assertRaisesRegex(AssertionError, "metadata mismatch"):
		assert_bit_exact("wrong shape", torch.ones(2, 2), torch.ones(1, 4))
	with TestCase().assertRaisesRegex(AssertionError, "metadata mismatch"):
		assert_bit_exact("wrong dtype", torch.zeros(1, 2).half(), torch.zeros(1, 1))
	with TestCase().assertRaisesRegex(AssertionError, "metadata mismatch"):
		assert_allclose("broadcast", torch.ones(2, 2), np.ones((1, 2), np.float32), 0, 0,
			kw_dtype=torch.float32, ort_dtype=np.float32)
	print("[PASS] comparison metadata guards")


def main() -> int:
	if not __debug__:
		raise RuntimeError("Run this suite without -O so structural assertions are enabled")
	WORK_ROOT.mkdir(parents=True, exist_ok=True)
	test_dual_frontend_models()
	test_handcrafted_onnx_semantics()
	test_onnx_negative_guards()
	test_weight_identity()
	test_precision_boundaries()
	test_fx_overloads_and_guards()
	test_onnx_semantic_edges()
	test_comparison_guards()
	print("All KernelWeave V3.5 dual-frontend (FX + ONNX + ORT + C++ kw-run) E2E tests passed!")
	return 0


if __name__ == "__main__":
	sys.exit(main())

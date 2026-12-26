#!/usr/bin/env python3
"""KernelWeave V4.1.4 真机 E2E 验收：3D Linear 折叠、原生 FP16 逐元素/SwiGLU 与 FX 前端。"""

import pathlib
import re
import subprocess
import sys
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from frontend.export_fx import export_fx_to_kw  # noqa: E402
from frontend.llama_block import V4_TOLERANCE_BASELINE  # noqa: E402
from tools.kw_py_runner import KwModelRunner  # noqa: E402


WORK_ROOT = KW_ROOT / "build" / "e2e" / "v4_1_4_frontend_fp16"
WS_BYTES_RE = re.compile(r"kw\.workspace_bytes\s*=\s*(\d+)\s*:\s*i64")


def compile_fx_package(
	mlir_path: pathlib.Path,
	weights_raw_dir: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
	plan_mode: str = "reuse",
	prepack: bool = True,
	fuse_silu_mul: bool = True,
) -> Tuple[str, str]:
	cmd = [
		"/bin/bash",
		str(KW_ROOT / "scripts" / "01_env.sh"),
		"python3",
		str(KW_ROOT / "tools" / "kwc.py"),
		str(mlir_path),
		"--out-dir", str(pkg_dir),
		"--dump-ir-dir", str(ir_dir),
		"--weights-dir", str(weights_raw_dir),
		"--no-fuse-bias-relu",
		f"--plan-memory-mode={plan_mode}",
	]
	cmd.append("--prepack" if prepack else "--no-prepack")
	cmd.append("--fuse-silu-mul" if fuse_silu_mul else "--no-fuse-silu-mul")
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"kwc.py failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)
	kw_text = (ir_dir / f"{mlir_path.stem}.kw.mlir").read_text(encoding="utf-8")
	rt_text = (ir_dir / f"{mlir_path.stem}.kw_rt.mlir").read_text(encoding="utf-8")
	return kw_text, rt_text


def run_cpp_kw_run(
	pkg_dir: pathlib.Path,
	inputs: List[torch.Tensor],
	out_dtype: torch.dtype,
	out_shape: tuple,
	work_dir: pathlib.Path,
	tag: str,
	use_cuda_graph: bool,
) -> torch.Tensor:
	out_bin = work_dir / f"{tag}_out.bin"
	cmd = [
		str(KW_ROOT / "build" / "runtime" / "kw-run"),
		"--model-dir", str(pkg_dir),
		"--output", str(out_bin),
		"--warmup", "2", "--iters", "5", "--rounds", "1",
	]
	if len(inputs) == 1:
		in_bin = work_dir / f"{tag}_in0.bin"
		in_bin.write_bytes(inputs[0].detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
		cmd.extend(["--input", str(in_bin)])
	if use_cuda_graph:
		cmd.append("--cuda-graph")
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"kw-run failed (rc={proc.returncode}, graph={use_cuda_graph}):\n"
			f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)
	return torch.frombuffer(bytearray(out_bin.read_bytes()), dtype=out_dtype).reshape(*out_shape)


def assert_bit_exact(label: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
	if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
		raise AssertionError(f"[FAIL] {label}: non-finite values detected")
	a_bytes = actual.detach().contiguous().cpu().view(torch.uint8)
	e_bytes = expected.detach().contiguous().cpu().view(torch.uint8)
	if not torch.equal(a_bytes, e_bytes):
		raise AssertionError(f"[FAIL] {label}: raw bytes differ")
	print(f"[PASS] {label:<54s} bit-exact")


def parse_ws_bytes(rt_text: str) -> int:
	m = WS_BYTES_RE.search(rt_text)
	if not m:
		raise RuntimeError("Missing kw.workspace_bytes attribute")
	return int(m.group(1))


class Linear3DModel(nn.Module):
	def __init__(self, hidden: int = 512) -> None:
		super().__init__()
		self.proj = nn.Linear(hidden, hidden, bias=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.proj(x)


class MhaViewTransposeModel(nn.Module):
	def forward(self, x: torch.Tensor) -> torch.Tensor:
		h = x.reshape(2, 17, 8, 64).transpose(1, 2).contiguous()
		h = F.silu(h)
		h = h.transpose(1, 2).contiguous().view(2, 17, 512)
		return h


class SwiGLUBoundaryModel(nn.Module):
	def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
		return F.silu(gate) * up


class SwiGLUFFNResidualModel(nn.Module):
	def __init__(self, hidden: int = 512, intermediate: int = 1408) -> None:
		super().__init__()
		self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
		self.up_proj = nn.Linear(hidden, intermediate, bias=False)
		self.down_proj = nn.Linear(intermediate, hidden, bias=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		h = F.silu(self.gate_proj(x)) * self.up_proj(x)
		return x + self.down_proj(h)


class MixedDtypeAddModel(nn.Module):
	def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
		return a + b


class MissingContiguousModel(nn.Module):
	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return x.transpose(1, 2).reshape(2, 17, 512)


class V3CompatSiluMulAddModel(nn.Module):
	def forward(self, g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
		return F.silu(g) * u + g


def test_3d_fp16_linear_via_fx() -> None:
	torch.manual_seed(4141)
	case_dir = WORK_ROOT / "linear_3d_fx"
	model = Linear3DModel(512).cuda().half().eval()
	x = (torch.randn(2, 17, 512, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	with torch.no_grad():
		ref = model(x)

	mlir_path, w_dir = export_fx_to_kw(
		model, x, case_dir / "fx_out", precision_mode="preserve_source"
	)
	mlir_src = mlir_path.read_text(encoding="utf-8")
	assert mlir_src.count("kw.reshape") == 2, f"Expected 2 reshapes for 3D linear:\n{mlir_src}"
	assert "kw.matmul" in mlir_src and "kw.cast" in mlir_src

	pkg_dir = case_dir / "pkg"
	compile_fx_package(mlir_path, w_dir, pkg_dir, case_dir / "ir", plan_mode="reuse", prepack=True)
	kw_out = KwModelRunner(pkg_dir, device="cuda").run(x)
	tol = V4_TOLERANCE_BASELINE["per_op_fp16_linear"]
	torch.testing.assert_close(kw_out.float(), ref.float(), atol=tol["atol"], rtol=tol["rtol"])
	max_abs = float((kw_out.float() - ref.float()).abs().max().item())
	print(f"[PASS] {'linear_3d_fx vs torch':<54s} max_abs={max_abs:.3e}")

	eager_out = run_cpp_kw_run(pkg_dir, [x], torch.float16, (2, 17, 512), case_dir, "eager", False)
	graph_out = run_cpp_kw_run(pkg_dir, [x], torch.float16, (2, 17, 512), case_dir, "graph", True)
	assert_bit_exact("linear_3d_fx vs kw-run eager", kw_out, eager_out)
	assert_bit_exact("linear_3d_fx eager vs cuda-graph", eager_out, graph_out)


def test_mha_view_transpose_via_fx() -> None:
	torch.manual_seed(4142)
	case_dir = WORK_ROOT / "mha_view_tr_fx"
	model = MhaViewTransposeModel().cuda().half().eval()
	x = torch.randn(2, 17, 512, device="cuda", dtype=torch.float16).contiguous()
	with torch.no_grad():
		ref = model(x)

	mlir_path, w_dir = export_fx_to_kw(
		model, x, case_dir / "fx_out", precision_mode="preserve_source"
	)
	mlir_src = mlir_path.read_text(encoding="utf-8")
	assert "kw.silu" in mlir_src and "tensor<2x8x17x64xf16>" in mlir_src, mlir_src
	assert mlir_src.count("kw.transpose") == 2, mlir_src

	outputs = {}
	for mode in ("none", "linear", "reuse"):
		pkg_dir = case_dir / f"pkg_{mode}"
		compile_fx_package(mlir_path, w_dir, pkg_dir, case_dir / f"ir_{mode}", plan_mode=mode, prepack=False)
		outputs[mode] = KwModelRunner(pkg_dir, device="cuda").run(x)

	tol = V4_TOLERANCE_BASELINE["per_op_fp16_elemwise_vs_torch"]
	torch.testing.assert_close(outputs["reuse"].float(), ref.float(), atol=tol["atol"], rtol=tol["rtol"])
	max_abs = float((outputs["reuse"].float() - ref.float()).abs().max().item())
	print(f"[PASS] {'mha_view_tr_fx reuse vs torch':<54s} max_abs={max_abs:.3e}")

	assert_bit_exact("mha_view_tr_fx none vs reuse", outputs["none"], outputs["reuse"])
	assert_bit_exact("mha_view_tr_fx linear vs reuse", outputs["linear"], outputs["reuse"])

	eager_out = run_cpp_kw_run(
		case_dir / "pkg_reuse", [x], torch.float16, (2, 17, 512), case_dir, "eager", False
	)
	graph_out = run_cpp_kw_run(
		case_dir / "pkg_reuse", [x], torch.float16, (2, 17, 512), case_dir, "graph", True
	)
	assert_bit_exact("mha_view_tr_fx reuse vs kw-run eager", outputs["reuse"], eager_out)
	assert_bit_exact("mha_view_tr_fx eager vs cuda-graph", eager_out, graph_out)


def test_3d_fp16_swiglu_ffn_and_rounding_boundary() -> None:
	torch.manual_seed(4143)

	# 1. 舍入反例边界验证：gate=1.0, up=2.5 融合前后均为 1.8271484375 且整张量 bit-exact
	b_dir = WORK_ROOT / "swiglu_boundary_fp16"
	b_model = SwiGLUBoundaryModel().cuda().half().eval()
	gate = (torch.randn(2, 17, 64, device="cuda", dtype=torch.float16) * 0.5).contiguous()
	up = (torch.randn(2, 17, 64, device="cuda", dtype=torch.float16) * 0.5).contiguous()
	gate[0, 0, 0] = 1.0
	up[0, 0, 0] = 2.5
	with torch.no_grad():
		b_ref = b_model(gate, up)

	b_mlir, b_wdir = export_fx_to_kw(
		b_model, (gate, up), b_dir / "fx_out", precision_mode="preserve_source"
	)
	b_outputs = {}
	for fused in (False, True):
		tag = "fused" if fused else "unfused"
		pkg_dir = b_dir / f"pkg_{tag}"
		kw_text, _ = compile_fx_package(
			b_mlir, b_wdir, pkg_dir, b_dir / f"ir_{tag}",
			plan_mode="reuse", prepack=False, fuse_silu_mul=fused,
		)
		if fused:
			assert "kw.silu_mul" in kw_text and "kw.silu " not in kw_text, kw_text
		else:
			assert "kw.silu_mul" not in kw_text, kw_text
		b_outputs[tag] = KwModelRunner(pkg_dir, device="cuda").run((gate, up))

	assert_bit_exact("swiglu_boundary_fp16 fused vs unfused", b_outputs["fused"], b_outputs["unfused"])
	val0 = float(b_outputs["fused"][0, 0, 0].item())
	assert val0 == 1.8271484375, f"Expected intermediate-rounded 1.8271484375, got {val0}"
	tol_e = V4_TOLERANCE_BASELINE["per_op_fp16_elemwise_vs_torch"]
	torch.testing.assert_close(b_outputs["fused"].float(), b_ref.float(), atol=tol_e["atol"], rtol=tol_e["rtol"])
	print(f"[PASS] {'swiglu_boundary_fp16 gate=1.0,up=2.5':<54s} val={val0:.10f}")

	# 2. Mini-LLaMA 3D FP16 SwiGLU FFN + Residual（hidden=512, intermediate=1408, [2,17,512]）
	f_dir = WORK_ROOT / "swiglu_ffn_3d_fp16"
	f_model = SwiGLUFFNResidualModel(512, 1408).cuda().half().eval()
	x = (torch.randn(2, 17, 512, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	with torch.no_grad():
		f_ref = f_model(x)

	f_mlir, f_wdir = export_fx_to_kw(
		f_model, x, f_dir / "fx_out", precision_mode="preserve_source"
	)
	f_outputs = {}
	f_ws = {}
	f_views = {}
	for fused in (False, True):
		tag = "fused" if fused else "unfused"
		pkg_dir = f_dir / f"pkg_{tag}"
		kw_text, rt_text = compile_fx_package(
			f_mlir, f_wdir, pkg_dir, f_dir / f"ir_{tag}",
			plan_mode="reuse", prepack=True, fuse_silu_mul=fused,
		)
		if fused:
			assert "kw.silu_mul" in kw_text, kw_text
			assert "kw_rt.silu_mul" in rt_text, rt_text
			assert "kw_rt.silu " not in rt_text and "kw_rt.mul" not in rt_text, rt_text
		f_ws[tag] = parse_ws_bytes(rt_text)
		f_views[tag] = rt_text.count("kw_rt.workspace_view")
		f_outputs[tag] = KwModelRunner(pkg_dir, device="cuda").run(x)

	assert f_views["fused"] == f_views["unfused"] - 1, f"Expected fusion to eliminate 1 workspace view: {f_views}"
	assert f_ws["fused"] <= f_ws["unfused"], f"Expected fused workspace <= unfused: {f_ws}"
	assert_bit_exact("swiglu_ffn_3d_fp16 fused vs unfused", f_outputs["fused"], f_outputs["unfused"])

	tol_b = V4_TOLERANCE_BASELINE["single_layer_block_fp16"]
	torch.testing.assert_close(f_outputs["fused"].float(), f_ref.float(), atol=tol_b["atol"], rtol=tol_b["rtol"])
	max_abs = float((f_outputs["fused"].float() - f_ref.float()).abs().max().item())
	print(
		f"[PASS] {'swiglu_ffn_3d_fp16 fused vs torch':<54s} "
		f"views={f_views['unfused']}->{f_views['fused']} ws={f_ws['fused']}B max_abs={max_abs:.3e}"
	)

	eager_out = run_cpp_kw_run(
		f_dir / "pkg_fused", [x], torch.float16, (2, 17, 512), f_dir, "eager", False
	)
	graph_out = run_cpp_kw_run(
		f_dir / "pkg_fused", [x], torch.float16, (2, 17, 512), f_dir, "graph", True
	)
	assert_bit_exact("swiglu_ffn_3d_fp16 fused vs kw-run eager", f_outputs["fused"], eager_out)
	assert_bit_exact("swiglu_ffn_3d_fp16 eager vs cuda-graph", eager_out, graph_out)


def test_fx_frontend_negative_guards() -> None:
	out_dir = WORK_ROOT / "negative_guards"
	x_nc = torch.randn(2, 8, 17, 64, dtype=torch.float16).transpose(1, 2)
	assert not x_nc.is_contiguous()

	# 1. 非连续输入 placeholder
	try:
		export_fx_to_kw(nn.Identity(), x_nc, out_dir / "nc_in", precision_mode="preserve_source")
		raise AssertionError("Expected ValueError for non-contiguous placeholder")
	except ValueError as err:
		assert "Non-contiguous input" in str(err), str(err)

	# 2. 漏写 .contiguous() 直接 reshape 非连续张量
	try:
		x_4d = torch.randn(2, 8, 17, 64, dtype=torch.float16)
		export_fx_to_kw(MissingContiguousModel(), x_4d, out_dir / "nc_reshape", precision_mode="preserve_source")
		raise AssertionError("Expected ValueError for non-contiguous reshape")
	except ValueError as err:
		assert "Non-contiguous input" in str(err), str(err)

	# 3. preserve_source 下混精度二元运算
	try:
		a16 = torch.randn(2, 17, 64, dtype=torch.float16)
		b32 = torch.randn(2, 17, 64, dtype=torch.float32)
		export_fx_to_kw(MixedDtypeAddModel(), (a16, b32), out_dir / "mixed_add", precision_mode="preserve_source")
		raise AssertionError("Expected ValueError for mixed-dtype add")
	except ValueError as err:
		assert "mixed precision" in str(err), str(err)

	# 4. 非法 precision_mode
	try:
		export_fx_to_kw(nn.Identity(), torch.randn(2, 4), out_dir / "bad_mode", precision_mode="bad")
		raise AssertionError("Expected ValueError for invalid precision_mode")
	except ValueError as err:
		assert "Invalid precision_mode" in str(err), str(err)

	print(f"[PASS] {'fx_frontend_negative_guards (4 cases)':<54s} fail-fast verified")


def test_v3_compat_default_unchanged() -> None:
	out_dir = WORK_ROOT / "v3_compat_check"
	g = torch.randn(2, 17, 64, dtype=torch.float16)
	u = torch.randn(2, 17, 64, dtype=torch.float16)
	mlir_path, _ = export_fx_to_kw(V3CompatSiluMulAddModel(), (g, u), out_dir)
	mlir_src = mlir_path.read_text(encoding="utf-8")
	assert "kw.silu " in mlir_src and "tensor<2x17x64xf32>" in mlir_src, mlir_src
	assert "kw.mul " in mlir_src and "kw.add " in mlir_src, mlir_src
	print(f"[PASS] {'v3_compat_default_unchanged':<54s} FP32 IR preserved")


def main() -> None:
	test_3d_fp16_linear_via_fx()
	test_mha_view_transpose_via_fx()
	test_3d_fp16_swiglu_ffn_and_rounding_boundary()
	test_fx_frontend_negative_guards()
	test_v3_compat_default_unchanged()
	print("All KernelWeave V4.1.4 frontend & native FP16 elemwise E2E tests passed!")


if __name__ == "__main__":
	main()
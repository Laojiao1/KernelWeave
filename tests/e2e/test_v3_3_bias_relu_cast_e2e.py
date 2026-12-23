#!/usr/bin/env python3
"""KernelWeave V3.3 BiasReLUCast 端到端数值、Workspace 压缩与双链路一致性真机 E2E 测试。"""

import json
import pathlib
import subprocess
import sys

import torch
import torch.nn as nn

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from frontend.export_fx import export_fx_to_kw  # noqa: E402
from tools.kw_py_runner import KwModelRunner  # noqa: E402


WORK_ROOT = KW_ROOT / "build" / "e2e" / "v3_3_brc"
KW_RUN = KW_ROOT / "build" / "runtime" / "kw-run"
REF_TOL = 2e-3


def compile_with_kwc(
	mlir_path: pathlib.Path,
	weights_raw_dir: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
	fuse_br: bool,
	fuse_brc: bool,
	plan_mode: str = "reuse",
) -> dict:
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
		"--fuse-bias-relu" if fuse_br else "--no-fuse-bias-relu",
		"--fuse-bias-relu-cast" if fuse_brc else "--no-fuse-bias-relu-cast",
		f"--plan-memory-mode={plan_mode}",
		"--gemm-policy=work",
	]
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"kwc.py failed (fuse_br={fuse_br}, fuse_brc={fuse_brc}, rc={proc.returncode}):\n"
			f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)
	return json.loads((pkg_dir / "weights.json").read_text(encoding="utf-8"))


def assert_bit_exact(label: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
	a = actual.detach().contiguous().cpu()
	e = expected.detach().contiguous().cpu()
	if not torch.isfinite(a.float()).all() or not torch.isfinite(e.float()).all():
		raise AssertionError(f"[FAIL] {label}: non-finite values detected!")
	# 直接按原始字节比较，兼容 FP32 与 FP16 并能捕获 -0.0/+0.0 等位模式差异。
	a_bytes = a.view(torch.uint8).numpy().tobytes()
	e_bytes = e.view(torch.uint8).numpy().tobytes()
	if a_bytes != e_bytes:
		max_abs = float((a.float() - e.float()).abs().max().item())
		raise AssertionError(f"[FAIL] {label}: raw bytes mismatch (max_abs_err={max_abs:.3e})")
	print(f"[PASS] {label:<48s} bit-exact")


def assert_close(label: str, actual: torch.Tensor, expected: torch.Tensor, tol: float = REF_TOL) -> None:
	a = actual.detach().float().cpu()
	e = expected.detach().float().cpu()
	if not torch.isfinite(a).all() or not torch.isfinite(e).all():
		raise AssertionError(f"[FAIL] {label}: non-finite values detected!")
	max_abs = float((a - e).abs().max().item())
	if max_abs > tol:
		raise AssertionError(f"[FAIL] {label}: max_abs_err={max_abs:.3e} > tol={tol:.1e}")
	print(f"[PASS] {label:<48s} max_abs_err={max_abs:.3e} (tol={tol:.1e})")


def precision_matched_mlp_ref(model: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
	# 对齐 KernelWeave 真实计算精度：GEMM/Bias/ReLU 保持 FP32，第 1 层后显式舍入回 FP16。
	l1, _, l2 = model[0], model[1], model[2]
	h = torch.relu(x.float() @ l1.weight.float().T + l1.bias.float()).half()
	return h.float() @ l2.weight.float().T + l2.bias.float()


def test_fp16_mlp_128_modes() -> None:
	torch.manual_seed(3341)
	model = nn.Sequential(
		nn.Linear(128, 256),
		nn.ReLU(),
		nn.Linear(256, 64),
	).cuda().half().eval()
	with torch.no_grad():
		for p in model.parameters():
			p.mul_(0.5)
	x = (torch.randn(128, 128, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	ref = precision_matched_mlp_ref(model, x)

	case_dir = WORK_ROOT / "fp16_mlp_128"
	mlir_path, raw_dir = export_fx_to_kw(model, x, case_dir / "fx_out")

	configs = [
		("br_only", True, False, 262144),
		("brc_chain", True, True, 196608),
		("brc_direct", False, True, 196608),
	]
	outputs = {}
	for tag, fuse_br, fuse_brc, exp_ws in configs:
		pkg_dir = case_dir / f"pkg_{tag}"
		ir_dir = case_dir / f"ir_{tag}"
		manifest = compile_with_kwc(mlir_path, raw_dir, pkg_dir, ir_dir, fuse_br, fuse_brc)
		assert manifest["workspace_bytes"] == exp_ws, (
			f"{tag}: got ws={manifest['workspace_bytes']}, expected {exp_ws}"
		)
		assert manifest["dynamic_allocs"] == 0

		kw_rt_text = (ir_dir / f"{mlir_path.stem}.kw_rt.mlir").read_text(encoding="utf-8")
		if fuse_brc:
			assert "kw_rt.bias_relu_cast" in kw_rt_text
			assert "kw_rt.bias_relu " not in kw_rt_text
			assert "kw_rt.cast " not in kw_rt_text
		else:
			assert "kw_rt.bias_relu " in kw_rt_text
			assert "kw_rt.cast " in kw_rt_text
			assert "kw_rt.bias_relu_cast" not in kw_rt_text

		runner = KwModelRunner(pkg_dir, device="cuda")
		outputs[tag] = runner.run(x)
		print(f"[PASS] fp16_mlp_128[{tag:<10s}] ws={manifest['workspace_bytes']} B dyn=0")

	assert_bit_exact("fp16_mlp_128 brc_chain vs br_only", outputs["brc_chain"], outputs["br_only"])
	assert_bit_exact("fp16_mlp_128 brc_direct vs brc_chain", outputs["brc_direct"], outputs["brc_chain"])
	assert_close("fp16_mlp_128 brc_chain vs Ref1", outputs["brc_chain"], ref)

	# 交叉验证 Python ctypes 与纯 C++ kw-run --cuda-graph 回放输出逐字节一致。
	in_bin = case_dir / "x.bin"
	out_bin = case_dir / "cpp_brc_graph_out.bin"
	in_bin.write_bytes(x.cpu().view(torch.uint8).numpy().tobytes())
	proc = subprocess.run(
		[
			str(KW_RUN),
			"--model-dir", str(case_dir / "pkg_brc_chain"),
			"--input", str(in_bin),
			"--output", str(out_bin),
			"--warmup", "2", "--iters", "5", "--rounds", "1",
			"--cuda-graph",
		],
		check=True,
		stdout=subprocess.PIPE,
		text=True,
	)
	assert "graph=1" in proc.stdout
	cpp_out = torch.frombuffer(bytearray(out_bin.read_bytes()), dtype=torch.float32).reshape(128, 64)
	assert_bit_exact("fp16_mlp_128 brc_chain py vs C++ graph", outputs["brc_chain"], cpp_out)


def test_two_layer_mlp_case(name: str, m: int, k: int, h: int, n: int, exp_br_ws: int, exp_brc_ws: int, seed: int) -> None:
	torch.manual_seed(seed)
	model = nn.Sequential(
		nn.Linear(k, h),
		nn.ReLU(),
		nn.Linear(h, n),
	).cuda().half().eval()
	with torch.no_grad():
		for p in model.parameters():
			p.mul_(0.5)
	x = (torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	ref = precision_matched_mlp_ref(model, x)

	case_dir = WORK_ROOT / name
	mlir_path, raw_dir = export_fx_to_kw(model, x, case_dir / "fx_out")

	m_br = compile_with_kwc(mlir_path, raw_dir, case_dir / "pkg_br", case_dir / "ir_br", True, False)
	m_brc = compile_with_kwc(mlir_path, raw_dir, case_dir / "pkg_brc", case_dir / "ir_brc", True, True)
	assert m_br["workspace_bytes"] == exp_br_ws, f"{name} br: {m_br['workspace_bytes']} != {exp_br_ws}"
	assert m_brc["workspace_bytes"] == exp_brc_ws, f"{name} brc: {m_brc['workspace_bytes']} != {exp_brc_ws}"
	assert m_br["dynamic_allocs"] == 0 and m_brc["dynamic_allocs"] == 0

	out_br = KwModelRunner(case_dir / "pkg_br", device="cuda").run(x)
	out_brc = KwModelRunner(case_dir / "pkg_brc", device="cuda").run(x)
	saved_pct = (1.0 - exp_brc_ws / exp_br_ws) * 100.0
	print(f"[PASS] {name} ws: {exp_br_ws} -> {exp_brc_ws} B (-{saved_pct:.2f}%)")
	assert_bit_exact(f"{name} brc vs br", out_brc, out_br)
	assert_close(f"{name} brc vs Ref1", out_brc, ref)


def test_terminal_linear_relu_f16() -> None:
	torch.manual_seed(3344)
	model = nn.Sequential(
		nn.Linear(128, 256),
		nn.ReLU(),
	).cuda().half().eval()
	with torch.no_grad():
		for p in model.parameters():
			p.mul_(0.5)
	x = (torch.randn(128, 128, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	ref = torch.relu(x.float() @ model[0].weight.float().T + model[0].bias.float()).half()

	case_dir = WORK_ROOT / "terminal_linear_relu_f16"
	mlir_path, raw_dir = export_fx_to_kw(model, x, case_dir / "fx_out", output_dtype="f16")

	# 末层 bias_relu_cast 直接写入外部 FP16 输出缓冲，Workspace 由 256 KiB 压到 128 KiB（-50%）。
	m_br = compile_with_kwc(mlir_path, raw_dir, case_dir / "pkg_br", case_dir / "ir_br", True, False)
	m_brc = compile_with_kwc(mlir_path, raw_dir, case_dir / "pkg_brc", case_dir / "ir_brc", True, True)
	assert m_br["workspace_bytes"] == 262144, f"got {m_br['workspace_bytes']}"
	assert m_brc["workspace_bytes"] == 131072, f"got {m_brc['workspace_bytes']}"
	assert m_br["dynamic_allocs"] == 0 and m_brc["dynamic_allocs"] == 0

	kw_rt_brc = (case_dir / "ir_brc" / f"{mlir_path.stem}.kw_rt.mlir").read_text(encoding="utf-8")
	assert "kw_rt.bias_relu_cast" in kw_rt_brc
	assert "kw_rt.cast " not in kw_rt_brc

	out_br = KwModelRunner(case_dir / "pkg_br", device="cuda").run(x)
	out_brc = KwModelRunner(case_dir / "pkg_brc", device="cuda").run(x)
	assert out_brc.dtype == torch.float16
	print("[PASS] terminal_linear_relu_f16 ws: 262144 -> 131072 B (-50.00%)")
	assert_bit_exact("terminal_linear_relu_f16 brc vs br", out_brc, out_br)
	assert_close("terminal_linear_relu_f16 brc vs Ref1", out_brc, ref)


def main() -> int:
	WORK_ROOT.mkdir(parents=True, exist_ok=True)
	test_fp16_mlp_128_modes()
	test_two_layer_mlp_case("fp16_odd_mlp", 37, 131, 259, 67, 76800, 57600, 3342)
	test_two_layer_mlp_case("fp16_mlp_512", 512, 512, 512, 512, 2097152, 1572864, 3343)
	test_terminal_linear_relu_f16()
	print("All KernelWeave V3.3 BiasReLUCast E2E tests passed!")
	return 0


if __name__ == "__main__":
	sys.exit(main())
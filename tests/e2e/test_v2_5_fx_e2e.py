#!/usr/bin/env python3
"""KernelWeave V2.5 端到端闭环测试：PyTorch nn.Module -> export_fx -> kwc -> model.so -> kw_py_runner 双参考对拍。"""

import pathlib
import subprocess
import sys
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from frontend.export_fx import export_fx_to_kw  # noqa: E402
from tools.kw_py_runner import KwModelRunner  # noqa: E402


WORK_ROOT = KW_ROOT / "build" / "e2e" / "v2_5_fx"


def compile_with_kwc(
	mlir_path: pathlib.Path,
	weights_raw_dir: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
	prepack: bool = True,
	fuse: bool = True,
	gemm_policy: Optional[str] = None,
) -> None:
	# 经 scripts/01_env.sh 隔离 Conda 环境变量后调用系统 python3 跑 kwc.py，确保编译器链路始终干净。
	cmd = [
		"/bin/bash",
		str(KW_ROOT / "scripts" / "01_env.sh"),
		"python3",
		str(KW_ROOT / "tools" / "kwc.py"),
		str(mlir_path),
		"--weights-dir", str(weights_raw_dir),
		"--out-dir", str(pkg_dir),
		"--dump-ir-dir", str(ir_dir),
		"--prepack" if prepack else "--no-prepack",
		"--fuse-bias-relu" if fuse else "--no-fuse-bias-relu",
	]
	if gemm_policy is not None:
		cmd.append(f"--gemm-policy={gemm_policy}")
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"kwc.py failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)


def assert_close(label: str, actual: torch.Tensor, expected: torch.Tensor, tol: float) -> float:
	a = actual.detach().float().cpu()
	e = expected.detach().float().cpu()
	if not torch.isfinite(a).all() or not torch.isfinite(e).all():
		raise AssertionError(f"[FAIL] {label}: non-finite values detected!")
	max_abs = float((a - e).abs().max().item())
	if max_abs > tol:
		raise AssertionError(f"[FAIL] {label}: max_abs_err={max_abs:.3e} > tol={tol:.1e}")
	print(f"[PASS] {label:<42s} max_abs_err={max_abs:.3e} (tol={tol:.1e})")
	return max_abs


def precision_matched_mlp_ref(model: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
	"""参考 1（严格精度对齐参考）：显式复现 KernelWeave FP16xFP16->FP32->Bias/ReLU->Cast(FP16)->Layer2。"""
	fc1, _, fc2 = model[0], model[1], model[2]
	h1 = F.linear(x.float(), fc1.weight.float(), fc1.bias.float())
	h2 = F.relu(h1)
	h2_f16 = h2.half()
	return F.linear(h2_f16.float(), fc2.weight.float(), fc2.bias.float())


def test_fp16_mlp_dual_ref_and_cpp_crosscheck() -> None:
	torch.manual_seed(2501)
	model = nn.Sequential(
		nn.Linear(128, 256),
		nn.ReLU(),
		nn.Linear(256, 64),
	).cuda().half().eval()
	# 缩小初始化幅度使输出数值处于典型推理区间
	with torch.no_grad():
		for p in model.parameters():
			p.mul_(0.5)
	x = (torch.randn(128, 128, device="cuda", dtype=torch.float16) * 0.25).contiguous()

	case_dir = WORK_ROOT / "fp16_mlp_128"
	mlir_path, raw_dir = export_fx_to_kw(model, x, case_dir / "fx_out")
	pkg_dir = case_dir / "pkg"
	ir_dir = case_dir / "ir"
	compile_with_kwc(mlir_path, raw_dir, pkg_dir, ir_dir, prepack=True, fuse=True)

	# 核对编译期自动完成预打包（wmma_64_aligned）与 Bias-ReLU 融合（alloc=4）
	rt_ir = (ir_dir / "model.kw_rt.mlir").read_text(encoding="utf-8")
	assert 'candidate = "wmma_64_aligned"' in rt_ir, "Expected wmma_64_aligned in model.kw_rt.mlir"
	assert "kw_rt.bias_relu" in rt_ir, "Expected kw_rt.bias_relu in model.kw_rt.mlir"
	assert rt_ir.count("kw_rt.alloc") == 4, f"Expected 4 allocs, got {rt_ir.count('kw_rt.alloc')}"

	runner = KwModelRunner(pkg_dir, device="cuda")
	kw_out = runner.run(x)

	with torch.no_grad():
		ref1 = precision_matched_mlp_ref(model, x)
		ref2 = model(x).float()

	assert_close("fp16_mlp vs Ref1 (precision-matched)", kw_out, ref1, 2e-3)
	assert_close("fp16_mlp vs Ref2 (native nn.Module)", kw_out, ref2, 5e-3)

	# 交叉验证：把同一份输入落盘交给纯 C++ kw-run 执行，验证 Python ctypes 与 C++ 输出逐字节一致。
	in_bin = case_dir / "x.bin"
	out_bin = case_dir / "cpp_out.bin"
	in_bin.write_bytes(x.cpu().view(torch.uint8).numpy().tobytes())
	subprocess.run(
		[
			str(KW_ROOT / "build" / "runtime" / "kw-run"),
			"--model-dir", str(pkg_dir),
			"--input", str(in_bin),
			"--output", str(out_bin),
			"--warmup", "2", "--iters", "5", "--rounds", "1",
		],
		check=True,
		stdout=subprocess.PIPE,
	)
	cpp_raw = torch.frombuffer(bytearray(out_bin.read_bytes()), dtype=torch.float32).reshape(128, 64)
	assert_close("fp16_mlp py_runner vs C++ kw-run", kw_out, cpp_raw, 0.0)


def test_fp16_odd_mlp_mixed_decision() -> None:
	torch.manual_seed(2502)
	model = nn.Sequential(
		nn.Linear(131, 259),
		nn.ReLU(),
		nn.Linear(259, 67),
	).cuda().half().eval()
	with torch.no_grad():
		for p in model.parameters():
			p.mul_(0.5)
	x = (torch.randn(37, 131, device="cuda", dtype=torch.float16) * 0.25).contiguous()

	case_dir = WORK_ROOT / "fp16_mlp_odd"
	mlir_path, raw_dir = export_fx_to_kw(model, x, case_dir / "fx_out")
	pkg_dir = case_dir / "pkg"
	ir_dir = case_dir / "ir"
	compile_with_kwc(mlir_path, raw_dir, pkg_dir, ir_dir, prepack=True, fuse=True, gemm_policy="work")

	rt_ir = (ir_dir / "model.kw_rt.mlir").read_text(encoding="utf-8")
	assert 'candidate = "wmma_64_general"' in rt_ir, "Layer 1 should pick wmma_64_general"
	assert 'candidate = "tiled"' in rt_ir, "Layer 2 (<1M) should stay tiled"
	assert "kw_rt.bias_relu" in rt_ir

	runner = KwModelRunner(pkg_dir, device="cuda")
	kw_out = runner.run(x)
	with torch.no_grad():
		ref1 = precision_matched_mlp_ref(model, x)
		ref2 = model(x).float()

	assert_close("fp16_odd_mlp vs Ref1 (precision-matched)", kw_out, ref1, 2e-3)
	assert_close("fp16_odd_mlp vs Ref2 (native nn.Module)", kw_out, ref2, 5e-3)


def test_fp32_mlp_and_special_linear_cases() -> None:
	# 1. FP32 两层 MLP（自定义 nn.Module + F.relu）
	class CustomFp32Mlp(nn.Module):
		def __init__(self) -> None:
			super().__init__()
			self.fc1 = nn.Linear(128, 256)
			self.fc2 = nn.Linear(256, 64)

		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return self.fc2(F.relu(self.fc1(x)))

	torch.manual_seed(2503)
	m_fp32 = CustomFp32Mlp().cuda().eval()
	x_fp32 = (torch.randn(128, 128, device="cuda", dtype=torch.float32) * 0.25).contiguous()
	d_fp32 = WORK_ROOT / "fp32_mlp_128"
	mlir_p, raw_d = export_fx_to_kw(m_fp32, x_fp32, d_fp32 / "fx_out")
	compile_with_kwc(mlir_p, raw_d, d_fp32 / "pkg", d_fp32 / "ir", prepack=True, fuse=True)

	rt_fp32 = (d_fp32 / "ir" / "model.kw_rt.mlir").read_text(encoding="utf-8")
	assert "kw_rt.bias_relu" in rt_fp32 and rt_fp32.count("kw_rt.alloc") == 3
	out_fp32 = KwModelRunner(d_fp32 / "pkg", device="cuda").run(x_fp32)
	with torch.no_grad():
		ref_fp32 = m_fp32(x_fp32)
	assert_close("fp32_custom_mlp vs native nn.Module", out_fp32, ref_fp32, 1e-4)

	# 2. 无偏置 Linear(bias=False) 与末层 Linear+ReLU（验证 alloc=1 复用输出缓冲）
	torch.manual_seed(2504)
	m_nobias = nn.Linear(128, 64, bias=False).cuda().half().eval()
	x_nb = (torch.randn(64, 128, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	d_nb = WORK_ROOT / "fp16_linear_nobias"
	mlir_nb, raw_nb = export_fx_to_kw(m_nobias, x_nb, d_nb / "fx_out")
	compile_with_kwc(mlir_nb, raw_nb, d_nb / "pkg", d_nb / "ir", prepack=True, fuse=True)
	out_nb = KwModelRunner(d_nb / "pkg", device="cuda").run(x_nb)
	with torch.no_grad():
		ref_nb = F.linear(x_nb.float(), m_nobias.weight.float(), None)
	assert_close("fp16_linear_nobias vs Ref1", out_nb, ref_nb, 2e-3)

	m_term = nn.Sequential(nn.Linear(512, 512), nn.ReLU()).cuda().half().eval()
	x_term = (torch.randn(512, 512, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	d_term = WORK_ROOT / "fp16_linear_relu_512"
	mlir_t, raw_t = export_fx_to_kw(m_term, x_term, d_term / "fx_out")
	compile_with_kwc(mlir_t, raw_t, d_term / "pkg", d_term / "ir", prepack=True, fuse=True)
	rt_t = (d_term / "ir" / "model.kw_rt.mlir").read_text(encoding="utf-8")
	assert "kw_rt.bias_relu" in rt_t and rt_t.count("kw_rt.alloc") == 1
	out_t = KwModelRunner(d_term / "pkg", device="cuda").run(x_term)
	with torch.no_grad():
		ref_t = F.relu(F.linear(x_term.float(), m_term[0].weight.float(), m_term[0].bias.float()))
	assert_close("fp16_terminal_linear_relu_512 vs Ref1", out_t, ref_t, 2e-3)


def test_negative_guards() -> None:
	# 1. 前端应拒绝未支持的算子（nn.Sigmoid）与未支持的精度（float64）
	bad_op_model = nn.Sequential(nn.Linear(16, 16), nn.Sigmoid()).eval()
	try:
		export_fx_to_kw(bad_op_model, torch.randn(8, 16), WORK_ROOT / "neg_op")
		raise AssertionError("Expected NotImplementedError for nn.Sigmoid")
	except NotImplementedError:
		print("[PASS] frontend_reject_unsupported_op (nn.Sigmoid)")

	bad_dt_model = nn.Linear(16, 16).double().eval()
	try:
		export_fx_to_kw(bad_dt_model, torch.randn(8, 16, dtype=torch.float64), WORK_ROOT / "neg_dt")
		raise AssertionError("Expected ValueError for float64")
	except ValueError:
		print("[PASS] frontend_reject_unsupported_dtype (float64)")

	# 2. Runner 应在调用 model.so 前拦截 CPU 张量、非连续视图、错误形状与错误精度
	runner = KwModelRunner(WORK_ROOT / "fp16_mlp_128" / "pkg", device="cuda")
	bad_cases = [
		("cpu_tensor", torch.randn(128, 128, dtype=torch.float16)),
		("non_contiguous", torch.randn(128, 128, device="cuda", dtype=torch.float16).t()),
		("wrong_shape", torch.randn(64, 128, device="cuda", dtype=torch.float16)),
		("wrong_dtype", torch.randn(128, 128, device="cuda", dtype=torch.float32)),
	]
	for name, bad_t in bad_cases:
		try:
			runner.run(bad_t)
			raise AssertionError(f"Expected ValueError for runner guard: {name}")
		except ValueError:
			print(f"[PASS] runner_reject_{name}")


def main() -> int:
	WORK_ROOT.mkdir(parents=True, exist_ok=True)
	test_fp16_mlp_dual_ref_and_cpp_crosscheck()
	test_fp16_odd_mlp_mixed_decision()
	test_fp32_mlp_and_special_linear_cases()
	test_negative_guards()
	print("All KernelWeave V2.5 torch.fx + ctypes zero-copy E2E tests passed!")
	return 0


if __name__ == "__main__":
	sys.exit(main())
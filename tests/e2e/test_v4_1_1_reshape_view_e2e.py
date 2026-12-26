#!/usr/bin/env python3
"""KernelWeave V4.1.1 真机 E2E 验收：kw.reshape 与零拷贝 kw_rt.reshape_view（--plan-memory-mode=none）。"""

import pathlib
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from frontend.kw_builder import save_array_bin  # noqa: E402
from frontend.llama_block import V4_TOLERANCE_BASELINE  # noqa: E402
from tools.kw_py_runner import KwModelRunner  # noqa: E402


WORK_ROOT = KW_ROOT / "build" / "e2e" / "v4_1_1_reshape_view"


def compile_mlir_with_kwc(
	mlir_path: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
	weights_raw_dir: pathlib.Path = None,
) -> None:
	cmd = [
		"/bin/bash",
		str(KW_ROOT / "scripts" / "01_env.sh"),
		"python3",
		str(KW_ROOT / "tools" / "kwc.py"),
		str(mlir_path),
		"--out-dir", str(pkg_dir),
		"--dump-ir-dir", str(ir_dir),
		"--no-prepack",
		"--no-fuse-bias-relu",
		"--no-fuse-silu-mul",
		"--plan-memory-mode=none",
	]
	if weights_raw_dir is not None:
		cmd.extend(["--weights-dir", str(weights_raw_dir)])
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"kwc.py failed (rc={proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)


def run_cpp_kw_run(
	pkg_dir: pathlib.Path,
	x: torch.Tensor,
	out_dtype: torch.dtype,
	out_shape: tuple,
	work_dir: pathlib.Path,
) -> torch.Tensor:
	in_bin = work_dir / "x.bin"
	out_bin = work_dir / "cpp_out.bin"
	in_bin.write_bytes(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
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
		stderr=subprocess.PIPE,
		text=True,
	)
	return torch.frombuffer(bytearray(out_bin.read_bytes()), dtype=out_dtype).reshape(*out_shape)


def assert_bit_exact(label: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
	if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
		raise AssertionError(f"[FAIL] {label}: non-finite values detected")
	a_bytes = actual.detach().contiguous().cpu().view(torch.uint8)
	e_bytes = expected.detach().contiguous().cpu().view(torch.uint8)
	if not torch.equal(a_bytes, e_bytes):
		raise AssertionError(f"[FAIL] {label}: raw bytes differ")
	print(f"[PASS] {label:<48s} bit-exact")


def test_3d_linear_via_reshape() -> None:
	torch.manual_seed(4111)
	case_dir = WORK_ROOT / "linear_3d_fp16"
	raw_dir = case_dir / "weights_raw"
	raw_dir.mkdir(parents=True, exist_ok=True)

	x = (torch.randn(2, 17, 64, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	w = (torch.randn(128, 64, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	w_np = np.frombuffer(w.cpu().view(torch.uint8).numpy().tobytes(), dtype=np.dtype("<f2")).reshape(128, 64)
	save_array_bin(w_np, raw_dir / "weight_0000.bin", "f16")

	mlir_path = case_dir / "model.mlir"
	mlir_path.write_text(
		"""module {
	kw.weight @w0 : tensor<128x64xf16> {layout = "NK", source = "weight_0000", transform = "none"}

	func.func @forward(%x: tensor<2x17x64xf16>) -> tensor<2x17x128xf16> {
		%x2d = kw.reshape %x : tensor<2x17x64xf16> -> tensor<34x64xf16>
		%w0 = kw.get_weight @w0 : tensor<128x64xf16>
		%mm = kw.matmul %x2d, %w0 {transpose_b = true} : (tensor<34x64xf16>, tensor<128x64xf16>) -> tensor<34x128xf32>
		%c16 = kw.cast %mm : tensor<34x128xf32> -> tensor<34x128xf16>
		%y3d = kw.reshape %c16 : tensor<34x128xf16> -> tensor<2x17x128xf16>
		return %y3d : tensor<2x17x128xf16>
	}
}
""",
		encoding="utf-8",
	)

	pkg_dir = case_dir / "pkg"
	ir_dir = case_dir / "ir"
	compile_mlir_with_kwc(mlir_path, pkg_dir, ir_dir, weights_raw_dir=raw_dir)

	rt_ir = (ir_dir / "model.kw_rt.mlir").read_text(encoding="utf-8")
	assert rt_ir.count("kw_rt.reshape_view") == 2, f"Expected 2 reshape_view ops:\n{rt_ir}"
	assert rt_ir.count("kw_rt.alloc") == 2, f"Expected 2 allocs:\n{rt_ir}"
	assert rt_ir.count("kw_rt.dealloc") == 2, f"Expected 2 deallocs:\n{rt_ir}"

	runner = KwModelRunner(pkg_dir, device="cuda")
	kw_out = runner.run(x)
	ref = F.linear(x.float(), w.float()).half()
	if not torch.isfinite(kw_out).all():
		raise AssertionError("Non-finite output in linear_3d_fp16")
	tol = V4_TOLERANCE_BASELINE["per_op_fp16_linear"]
	torch.testing.assert_close(kw_out.float(), ref.float(), atol=tol["atol"], rtol=tol["rtol"])
	max_abs = float((kw_out.float() - ref.float()).abs().max().item())
	print(f"[PASS] {'linear_3d_fp16 vs ref':<48s} max_abs_err={max_abs:.3e}")

	cpp_out = run_cpp_kw_run(pkg_dir, x, torch.float16, (2, 17, 128), case_dir)
	assert_bit_exact("linear_3d_fp16 py_runner vs C++ kw-run", kw_out, cpp_out)


def test_4d_view_relu_roundtrip() -> None:
	torch.manual_seed(4112)
	case_dir = WORK_ROOT / "view_4d_relu_fp32"
	case_dir.mkdir(parents=True, exist_ok=True)
	x = torch.randn(2, 17, 64, device="cuda", dtype=torch.float32).contiguous()

	mlir_path = case_dir / "model.mlir"
	mlir_path.write_text(
		"""module {
	func.func @forward(%x: tensor<2x17x64xf32>) -> tensor<34x64xf32> {
		%r4d = kw.reshape %x : tensor<2x17x64xf32> -> tensor<2x17x2x32xf32>
		%act = kw.relu %r4d : tensor<2x17x2x32xf32> -> tensor<2x17x2x32xf32>
		%r2d = kw.reshape %act : tensor<2x17x2x32xf32> -> tensor<34x64xf32>
		return %r2d : tensor<34x64xf32>
	}
}
""",
		encoding="utf-8",
	)

	pkg_dir = case_dir / "pkg"
	ir_dir = case_dir / "ir"
	compile_mlir_with_kwc(mlir_path, pkg_dir, ir_dir)

	rt_ir = (ir_dir / "model.kw_rt.mlir").read_text(encoding="utf-8")
	assert rt_ir.count("kw_rt.reshape_view") == 2, f"Expected 2 reshape_view ops:\n{rt_ir}"
	assert rt_ir.count("kw_rt.alloc") == 1, f"Expected 1 alloc:\n{rt_ir}"
	assert rt_ir.count("kw_rt.dealloc") == 1, f"Expected 1 dealloc:\n{rt_ir}"

	runner = KwModelRunner(pkg_dir, device="cuda")
	kw_out = runner.run(x)
	ref = torch.relu(x).reshape(34, 64)
	assert_bit_exact("view_4d_relu_fp32 vs torch", kw_out, ref)

	cpp_out = run_cpp_kw_run(pkg_dir, x, torch.float32, (34, 64), case_dir)
	assert_bit_exact("view_4d_relu_fp32 py_runner vs C++ kw-run", kw_out, cpp_out)


def test_pure_reshape_passthrough() -> None:
	torch.manual_seed(4113)
	case_dir = WORK_ROOT / "pure_reshape_fp16"
	case_dir.mkdir(parents=True, exist_ok=True)
	x = torch.randn(2, 17, 64, device="cuda", dtype=torch.float16).contiguous()

	mlir_path = case_dir / "model.mlir"
	mlir_path.write_text(
		"""module {
	func.func @forward(%x: tensor<2x17x64xf16>) -> tensor<2x17x2x32xf16> {
		%y = kw.reshape %x : tensor<2x17x64xf16> -> tensor<2x17x2x32xf16>
		return %y : tensor<2x17x2x32xf16>
	}
}
""",
		encoding="utf-8",
	)

	pkg_dir = case_dir / "pkg"
	ir_dir = case_dir / "ir"
	compile_mlir_with_kwc(mlir_path, pkg_dir, ir_dir)

	rt_ir = (ir_dir / "model.kw_rt.mlir").read_text(encoding="utf-8")
	assert rt_ir.count("kw_rt.reshape_view") == 1, f"Expected 1 reshape_view op:\n{rt_ir}"
	assert rt_ir.count("kw_rt.alloc") == 0, f"Expected 0 allocs:\n{rt_ir}"
	assert rt_ir.count("kw_rt.dealloc") == 0, f"Expected 0 deallocs:\n{rt_ir}"
	assert "kw_rt.cast" in rt_ir, f"Expected fallback kw_rt.cast copy:\n{rt_ir}"

	runner = KwModelRunner(pkg_dir, device="cuda")
	kw_out = runner.run(x)
	ref = x.reshape(2, 17, 2, 32)
	assert_bit_exact("pure_reshape_fp16 vs torch", kw_out, ref)

	cpp_out = run_cpp_kw_run(pkg_dir, x, torch.float16, (2, 17, 2, 32), case_dir)
	assert_bit_exact("pure_reshape_fp16 py_runner vs C++ kw-run", kw_out, cpp_out)


def main() -> None:
	test_3d_linear_via_reshape()
	test_4d_view_relu_roundtrip()
	test_pure_reshape_passthrough()
	print("All KernelWeave V4.1.1 reshape & zero-copy view E2E tests passed!")


if __name__ == "__main__":
	main()
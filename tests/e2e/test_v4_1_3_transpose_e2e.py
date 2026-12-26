#!/usr/bin/env python3
"""KernelWeave V4.1.3 真机 E2E 验收：2D～4D kw.transpose、组合置换折叠与 MHA 往返。"""

import pathlib
import re
import subprocess
import sys
from typing import List, Tuple

import torch

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from tools.kw_py_runner import KwModelRunner  # noqa: E402


WORK_ROOT = KW_ROOT / "build" / "e2e" / "v4_1_3_transpose"
WS_BYTES_RE = re.compile(r"kw\.workspace_bytes\s*=\s*(\d+)\s*:\s*i64")


def compile_kw_mlir(
	mlir_path: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
	plan_mode: str = "reuse",
) -> Tuple[str, str]:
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
		f"--plan-memory-mode={plan_mode}",
	]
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
	x: torch.Tensor,
	out_dtype: torch.dtype,
	out_shape: tuple,
	work_dir: pathlib.Path,
	tag: str,
	use_cuda_graph: bool,
) -> torch.Tensor:
	in_bin = work_dir / f"{tag}_in.bin"
	out_bin = work_dir / f"{tag}_out.bin"
	in_bin.write_bytes(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
	cmd = [
		str(KW_ROOT / "build" / "runtime" / "kw-run"),
		"--model-dir", str(pkg_dir),
		"--input", str(in_bin),
		"--output", str(out_bin),
		"--warmup", "2", "--iters", "5", "--rounds", "1",
	]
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


def run_single_case(
	name: str,
	mlir_text: str,
	x: torch.Tensor,
	ref: torch.Tensor,
	expect_kw_substring: str = "",
	expect_transpose_count: int = 1,
) -> None:
	case_dir = WORK_ROOT / name
	case_dir.mkdir(parents=True, exist_ok=True)
	mlir_path = case_dir / "model.mlir"
	mlir_path.write_text(mlir_text, encoding="utf-8")

	pkg_dir = case_dir / "pkg"
	ir_dir = case_dir / "ir"
	kw_text, rt_text = compile_kw_mlir(mlir_path, pkg_dir, ir_dir, plan_mode="reuse")
	if expect_kw_substring:
		assert expect_kw_substring in kw_text, f"Missing '{expect_kw_substring}' in:\n{kw_text}"
	assert kw_text.count("kw.transpose") == expect_transpose_count, f"Unexpected kw.transpose count:\n{kw_text}"
	assert rt_text.count("kw_rt.alloc") == 0, f"Expected direct-to-output zero alloc:\n{rt_text}"

	kw_out = KwModelRunner(pkg_dir, device="cuda").run(x)
	assert_bit_exact(f"{name} vs torch", kw_out, ref)

	eager_out = run_cpp_kw_run(pkg_dir, x, ref.dtype, tuple(ref.shape), case_dir, "eager", False)
	graph_out = run_cpp_kw_run(pkg_dir, x, ref.dtype, tuple(ref.shape), case_dir, "graph", True)
	assert_bit_exact(f"{name} vs kw-run eager", kw_out, eager_out)
	assert_bit_exact(f"{name} eager vs cuda-graph", eager_out, graph_out)


def test_2d_3d_4d_transpose_e2e() -> None:
	torch.manual_seed(4131)

	# 1. 2D FP32 奇数尺寸（省略默认 perm）
	x2d = torch.randn(37, 259, device="cuda", dtype=torch.float32).contiguous()
	run_single_case(
		"tr2d_odd_f32",
		"""module {
	func.func @forward(%x: tensor<37x259xf32>) -> tensor<259x37xf32> {
		%y = kw.transpose %x : tensor<37x259xf32> -> tensor<259x37xf32>
		return %y : tensor<259x37xf32>
	}
}
""",
		x2d,
		x2d.permute(1, 0).contiguous(),
	)

	# 2. 3D [2,2,2] 反例：双转置须折叠为 perm=[1,2,0] 并产出 [0,4,1,5,2,6,3,7]
	x3d = torch.arange(8, device="cuda", dtype=torch.float32).reshape(2, 2, 2).contiguous()
	ref3d = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device="cuda", dtype=torch.float32).reshape(2, 2, 2)
	run_single_case(
		"tr3d_counterexample_fold",
		"""module {
	func.func @forward(%x: tensor<2x2x2xf32>) -> tensor<2x2x2xf32> {
		%t1 = kw.transpose %x {perm = array<i64: 1, 0, 2>} : tensor<2x2x2xf32> -> tensor<2x2x2xf32>
		%t2 = kw.transpose %t1 {perm = array<i64: 0, 2, 1>} : tensor<2x2x2xf32> -> tensor<2x2x2xf32>
		return %t2 : tensor<2x2x2xf32>
	}
}
""",
		x3d,
		ref3d,
		expect_kw_substring="perm = array<i64: 1, 2, 0>",
		expect_transpose_count=1,
	)

	# 3. 4D FP16 MHA 前向置换 [2,17,8,64] -> [2,8,17,64]
	q_in = torch.randn(2, 17, 8, 64, device="cuda", dtype=torch.float16).contiguous()
	run_single_case(
		"tr4d_mha_fwd_f16",
		"""module {
	func.func @forward(%x: tensor<2x17x8x64xf16>) -> tensor<2x8x17x64xf16> {
		%y = kw.transpose %x {perm = array<i64: 0, 2, 1, 3>} : tensor<2x17x8x64xf16> -> tensor<2x8x17x64xf16>
		return %y : tensor<2x8x17x64xf16>
	}
}
""",
		q_in,
		q_in.permute(0, 2, 1, 3).contiguous(),
		expect_kw_substring="perm = array<i64: 0, 2, 1, 3>",
	)

	# 4. 4D FP16 MHA 反向置换 [2,8,17,64] -> [2,17,8,64]
	q_bhsd = torch.randn(2, 8, 17, 64, device="cuda", dtype=torch.float16).contiguous()
	run_single_case(
		"tr4d_mha_inv_f16",
		"""module {
	func.func @forward(%x: tensor<2x8x17x64xf16>) -> tensor<2x17x8x64xf16> {
		%y = kw.transpose %x {perm = array<i64: 0, 2, 1, 3>} : tensor<2x8x17x64xf16> -> tensor<2x17x8x64xf16>
		return %y : tensor<2x17x8x64xf16>
	}
}
""",
		q_bhsd,
		q_bhsd.permute(0, 2, 1, 3).contiguous(),
		expect_kw_substring="perm = array<i64: 0, 2, 1, 3>",
	)


def test_mha_layout_roundtrip_workspace_and_graph() -> None:
	torch.manual_seed(4132)
	case_dir = WORK_ROOT / "mha_layout_roundtrip"
	case_dir.mkdir(parents=True, exist_ok=True)
	mlir_path = case_dir / "model.mlir"
	mlir_path.write_text(
		"""module {
	func.func @forward(%x: tensor<2x17x512xf16>) -> tensor<2x17x512xf16> {
		%q4 = kw.reshape %x : tensor<2x17x512xf16> -> tensor<2x17x8x64xf16>
		%qt = kw.transpose %q4 {perm = array<i64: 0, 2, 1, 3>} : tensor<2x17x8x64xf16> -> tensor<2x8x17x64xf16>
		%qf = kw.cast %qt : tensor<2x8x17x64xf16> -> tensor<2x8x17x64xf32>
		%qr = kw.relu %qf : tensor<2x8x17x64xf32> -> tensor<2x8x17x64xf32>
		%qh = kw.cast %qr : tensor<2x8x17x64xf32> -> tensor<2x8x17x64xf16>
		%qo = kw.transpose %qh {perm = array<i64: 0, 2, 1, 3>} : tensor<2x8x17x64xf16> -> tensor<2x17x8x64xf16>
		%y = kw.reshape %qo : tensor<2x17x8x64xf16> -> tensor<2x17x512xf16>
		return %y : tensor<2x17x512xf16>
	}
}
""",
		encoding="utf-8",
	)

	x = torch.randn(2, 17, 512, device="cuda", dtype=torch.float16).contiguous()
	ref = (
		torch.relu(x.reshape(2, 17, 8, 64).permute(0, 2, 1, 3).contiguous().float())
		.half()
		.permute(0, 2, 1, 3)
		.contiguous()
		.reshape(2, 17, 512)
	)

	outputs = {}
	ws_map = {}
	for mode in ("none", "linear", "reuse"):
		pkg_dir = case_dir / f"pkg_{mode}"
		ir_dir = case_dir / f"ir_{mode}"
		_, rt_text = compile_kw_mlir(mlir_path, pkg_dir, ir_dir, plan_mode=mode)
		m = WS_BYTES_RE.search(rt_text)
		assert m is not None, f"Missing kw.workspace_bytes for mode={mode}"
		ws_map[mode] = int(m.group(1))
		if mode != "none":
			assert rt_text.count("kw_rt.alloc") == 0, f"Unexpected alloc in mode={mode}"
		outputs[mode] = KwModelRunner(pkg_dir, device="cuda").run(x)

	assert ws_map["linear"] == 243712, f"Expected linear=243712, got {ws_map['linear']}"
	assert ws_map["reuse"] == 174080, f"Expected reuse=174080, got {ws_map['reuse']}"
	ratio = (ws_map["linear"] - ws_map["reuse"]) * 100.0 / ws_map["linear"]
	print(f"[PASS] {'mha_roundtrip workspace compression':<54s} {ws_map['linear']}->{ws_map['reuse']}B ({ratio:.2f}%)")

	assert_bit_exact("mha_roundtrip reuse vs torch", outputs["reuse"], ref)
	assert_bit_exact("mha_roundtrip none vs reuse", outputs["none"], outputs["reuse"])
	assert_bit_exact("mha_roundtrip linear vs reuse", outputs["linear"], outputs["reuse"])

	eager_out = run_cpp_kw_run(
		case_dir / "pkg_reuse", x, torch.float16, (2, 17, 512), case_dir, "eager", False
	)
	graph_out = run_cpp_kw_run(
		case_dir / "pkg_reuse", x, torch.float16, (2, 17, 512), case_dir, "graph", True
	)
	assert_bit_exact("mha_roundtrip reuse vs kw-run eager", outputs["reuse"], eager_out)
	assert_bit_exact("mha_roundtrip eager vs cuda-graph", eager_out, graph_out)


def main() -> None:
	test_2d_3d_4d_transpose_e2e()
	test_mha_layout_roundtrip_workspace_and_graph()
	print("All KernelWeave V4.1.3 multi-dim transpose E2E tests passed!")


if __name__ == "__main__":
	main()
#!/usr/bin/env python3
"""KernelWeave V4.1.2 真机 E2E 验收：别名感知静态显存规划（防覆盖 + 复用压缩 + CUDA Graph）。"""

import json
import pathlib
import re
import subprocess
import sys
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from frontend.kw_builder import save_array_bin  # noqa: E402
from tools.kw_py_runner import KwModelRunner  # noqa: E402


WORK_ROOT = KW_ROOT / "build" / "e2e" / "v4_1_2_alias_memory"
WS_BYTES_RE = re.compile(r"kw\.workspace_bytes\s*=\s*(\d+)\s*:\s*i64")
WS_OFFSET_RE = re.compile(r"kw_rt\.workspace_view\s+%[A-Za-z0-9_]+\s*\{offset\s*=\s*(\d+)\s*:\s*i64\}")


def run_env_cmd(cmd: List[str]) -> None:
	full_cmd = ["/bin/bash", str(KW_ROOT / "scripts" / "01_env.sh")] + cmd
	proc = subprocess.run(full_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
			f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)


def compile_kw_mlir(
	mlir_path: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
	plan_mode: str,
	weights_raw_dir: Optional[pathlib.Path] = None,
	prepack: bool = False,
) -> str:
	cmd = [
		"python3",
		str(KW_ROOT / "tools" / "kwc.py"),
		str(mlir_path),
		"--out-dir", str(pkg_dir),
		"--dump-ir-dir", str(ir_dir),
		"--no-fuse-bias-relu",
		"--no-fuse-silu-mul",
		f"--plan-memory-mode={plan_mode}",
	]
	cmd.append("--prepack" if prepack else "--no-prepack")
	if weights_raw_dir is not None:
		cmd.extend(["--weights-dir", str(weights_raw_dir)])
	run_env_cmd(cmd)
	return (ir_dir / f"{mlir_path.stem}.kw_rt.mlir").read_text(encoding="utf-8")


def compile_raw_kw_rt_mlir(
	kw_rt_src: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
	plan_mode: str,
	in_shape: List[int],
	out_shape: List[int],
	dtype_str: str,
) -> str:
	# 直接从 kw_rt 编译，绕过 kw 层 FoldChainedReshapePattern，确保真机测到两级 reshape_view 别名链。
	pkg_dir.mkdir(parents=True, exist_ok=True)
	ir_dir.mkdir(parents=True, exist_ok=True)
	kw_opt = str(KW_ROOT / "build" / "compiler" / "bin" / "kw-opt")
	runtime_dir = str(KW_ROOT / "build" / "runtime")

	planned_mlir = ir_dir / f"{kw_rt_src.stem}.{plan_mode}.kw_rt.mlir"
	llvm_mlir = ir_dir / f"{kw_rt_src.stem}.{plan_mode}.llvm.mlir"
	ll_path = ir_dir / f"{kw_rt_src.stem}.{plan_mode}.ll"
	obj_path = ir_dir / f"{kw_rt_src.stem}.{plan_mode}.o"
	so_path = pkg_dir / "model.so"

	run_env_cmd([kw_opt, str(kw_rt_src), f"--kw-plan-memory=mode={plan_mode}", "-o", str(planned_mlir)])
	rt_text = planned_mlir.read_text(encoding="utf-8")
	ws_match = WS_BYTES_RE.search(rt_text)
	if not ws_match:
		raise RuntimeError(f"Missing kw.workspace_bytes in {planned_mlir}")
	ws_bytes = int(ws_match.group(1))
	dyn_allocs = rt_text.count("kw_rt.alloc")
	if plan_mode != "none" and dyn_allocs != 0:
		raise AssertionError(f"Expected 0 dynamic allocs in {plan_mode}, got {dyn_allocs}")

	run_env_cmd([kw_opt, str(planned_mlir), "--kw-lower-to-llvm", "-o", str(llvm_mlir)])
	run_env_cmd(["mlir-translate", "--mlir-to-llvmir", str(llvm_mlir), "-o", str(ll_path)])
	run_env_cmd(["llc", "-relocation-model=pic", "-filetype=obj", "-O3", str(ll_path), "-o", str(obj_path)])
	run_env_cmd([
		"g++", "-shared", str(obj_path),
		f"-L{runtime_dir}", f"-Wl,-rpath,{runtime_dir}",
		"-lkernelweave_cuda_rt", "-o", str(so_path),
	])

	(pkg_dir / "weights.bin").write_bytes(b"")
	manifest = {
		"version": 1,
		"abi_version": 2,
		"memory_plan_mode": plan_mode,
		"workspace_bytes": ws_bytes,
		"dynamic_allocs": dyn_allocs,
		"bin_file": "weights.bin",
		"total_bytes": 0,
		"inputs": [{"name": "in0", "dtype": dtype_str, "shape": in_shape}],
		"outputs": [{"name": "out0", "dtype": dtype_str, "shape": out_shape}],
		"weights": [],
	}
	(pkg_dir / "weights.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
	return rt_text


def parse_ws_info(rt_text: str) -> Tuple[int, List[int], int]:
	m = WS_BYTES_RE.search(rt_text)
	if not m:
		raise RuntimeError("Missing kw.workspace_bytes attribute")
	ws_bytes = int(m.group(1))
	offsets = [int(x) for x in WS_OFFSET_RE.findall(rt_text)]
	dyn_allocs = rt_text.count("kw_rt.alloc")
	return ws_bytes, offsets, dyn_allocs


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


def test_chained_view_overlap_protection() -> None:
	torch.manual_seed(4121)
	case_dir = WORK_ROOT / "chained_view_overlap"
	case_dir.mkdir(parents=True, exist_ok=True)
	kw_rt_src = case_dir / "model.kw_rt.mlir"
	kw_rt_src.write_text(
		"""module {
	func.func @forward(%x: !kw_rt.buffer<tensor<2x16x64xf32>>, %out: !kw_rt.buffer<tensor<32x64xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> i32 attributes {kw.num_inputs = 1 : i32, kw.num_outputs = 1 : i32, kw.workspace_bytes = 0 : i64} {
		%x2d = kw_rt.reshape_view %x : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<32x64xf32>>
		%a = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<2x16x64xf32>>
		kw_rt.relu %x, %a, %st : (<tensor<2x16x64xf32>>, <tensor<2x16x64xf32>>, !kw_rt.stream)
		%v1 = kw_rt.reshape_view %a : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<2x16x2x32xf32>>
		%v2 = kw_rt.reshape_view %v1 : (!kw_rt.buffer<tensor<2x16x2x32xf32>>) -> <tensor<32x64xf32>>
		%b = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<32x64xf32>>
		kw_rt.silu %x2d, %b, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		kw_rt.add %v2, %b, %out, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		%c0 = arith.constant 0 : i32
		kw_rt.dealloc %b, %st : (<tensor<32x64xf32>>, !kw_rt.stream)
		kw_rt.dealloc %a, %st : (<tensor<2x16x64xf32>>, !kw_rt.stream)
		return %c0 : i32
	}
}
""",
		encoding="utf-8",
	)

	x = torch.randn(2, 16, 64, device="cuda", dtype=torch.float32).contiguous()
	ref = (torch.relu(x).reshape(32, 64) + F.silu(x.reshape(32, 64))).contiguous()
	corrupted_ref = (2.0 * F.silu(x.reshape(32, 64))).contiguous()

	outputs = {}
	for mode in ("none", "linear", "reuse"):
		pkg_dir = case_dir / f"pkg_{mode}"
		ir_dir = case_dir / "ir"
		rt_text = compile_raw_kw_rt_mlir(
			kw_rt_src, pkg_dir, ir_dir, mode, [2, 16, 64], [32, 64], "f32"
		)
		if mode == "reuse":
			ws_bytes, offsets, dyn_allocs = parse_ws_info(rt_text)
			assert dyn_allocs == 0, f"Expected 0 dyn allocs, got {dyn_allocs}"
			assert ws_bytes == 16384, f"Expected workspace_bytes=16384, got {ws_bytes}"
			assert offsets == [0, 8192], f"Overlapping or unexpected offsets: {offsets}"
			assert rt_text.count("kw_rt.reshape_view") == 3, f"Expected 3 reshape_view ops:\n{rt_text}"
		outputs[mode] = KwModelRunner(pkg_dir, device="cuda").run(x)

	torch.testing.assert_close(outputs["reuse"], ref, atol=1e-5, rtol=1e-5)
	corrupt_diff = float((outputs["reuse"] - corrupted_ref).abs().max().item())
	assert corrupt_diff > 0.1, f"Suspiciously close to overwrite-corrupted result: {corrupt_diff}"
	max_abs = float((outputs["reuse"] - ref).abs().max().item())
	print(f"[PASS] {'chained_view_overlap reuse vs torch':<54s} ws=16384B max_abs={max_abs:.3e}")

	assert_bit_exact("chained_view_overlap none vs reuse", outputs["none"], outputs["reuse"])
	assert_bit_exact("chained_view_overlap linear vs reuse", outputs["linear"], outputs["reuse"])

	eager_out = run_cpp_kw_run(
		case_dir / "pkg_reuse", x, torch.float32, (32, 64), case_dir, "eager", False
	)
	graph_out = run_cpp_kw_run(
		case_dir / "pkg_reuse", x, torch.float32, (32, 64), case_dir, "graph", True
	)
	assert_bit_exact("chained_view_overlap reuse vs kw-run eager", outputs["reuse"], eager_out)
	assert_bit_exact("chained_view_overlap kw-run eager vs cuda-graph", eager_out, graph_out)


def test_fanout_view_overlap_and_reuse_e2e() -> None:
	torch.manual_seed(4122)
	case_dir = WORK_ROOT / "fanout_view_reuse"
	case_dir.mkdir(parents=True, exist_ok=True)
	mlir_path = case_dir / "model.mlir"
	mlir_path.write_text(
		"""module {
	func.func @forward(%x: tensor<2x16x64xf32>) -> tensor<32x64xf32> {
		%a = kw.relu %x : tensor<2x16x64xf32> -> tensor<2x16x64xf32>
		%v1 = kw.reshape %a : tensor<2x16x64xf32> -> tensor<2x16x2x32xf32>
		%v2 = kw.reshape %a : tensor<2x16x64xf32> -> tensor<32x64xf32>
		%b = kw.silu %v1 : tensor<2x16x2x32xf32> -> tensor<2x16x2x32xf32>
		%b2d = kw.reshape %b : tensor<2x16x2x32xf32> -> tensor<32x64xf32>
		%c = kw.mul %b2d, %b2d : (tensor<32x64xf32>, tensor<32x64xf32>) -> tensor<32x64xf32>
		%d = kw.add %v2, %c : (tensor<32x64xf32>, tensor<32x64xf32>) -> tensor<32x64xf32>
		%out = kw.silu %d : tensor<32x64xf32> -> tensor<32x64xf32>
		return %out : tensor<32x64xf32>
	}
}
""",
		encoding="utf-8",
	)

	x = torch.randn(2, 16, 64, device="cuda", dtype=torch.float32).contiguous()
	a = torch.relu(x)
	b = F.silu(a.reshape(2, 16, 2, 32)).reshape(32, 64)
	ref = F.silu(a.reshape(32, 64) + b * b).contiguous()

	outputs = {}
	ws_stats = {}
	for mode in ("none", "linear", "reuse"):
		pkg_dir = case_dir / f"pkg_{mode}"
		ir_dir = case_dir / f"ir_{mode}"
		rt_text = compile_kw_mlir(mlir_path, pkg_dir, ir_dir, mode)
		ws_stats[mode] = parse_ws_info(rt_text)
		outputs[mode] = KwModelRunner(pkg_dir, device="cuda").run(x)

	lin_ws, _, lin_dyn = ws_stats["linear"]
	reuse_ws, reuse_offs, reuse_dyn = ws_stats["reuse"]
	assert lin_dyn == 0 and reuse_dyn == 0, f"Unexpected dynamic allocs: linear={lin_dyn}, reuse={reuse_dyn}"
	assert lin_ws == 32768, f"Expected linear workspace_bytes=32768, got {lin_ws}"
	assert reuse_ws == 24576, f"Expected reuse workspace_bytes=24576, got {reuse_ws}"
	assert reuse_offs == [0, 8192, 16384, 8192], f"Unexpected reuse offsets: {reuse_offs}"

	torch.testing.assert_close(outputs["reuse"], ref, atol=1e-5, rtol=1e-5)
	max_abs = float((outputs["reuse"] - ref).abs().max().item())
	print(f"[PASS] {'fanout_view_reuse vs torch':<54s} {lin_ws}->{reuse_ws}B max_abs={max_abs:.3e}")

	assert_bit_exact("fanout_view_reuse none vs reuse", outputs["none"], outputs["reuse"])
	assert_bit_exact("fanout_view_reuse linear vs reuse", outputs["linear"], outputs["reuse"])

	eager_out = run_cpp_kw_run(
		case_dir / "pkg_reuse", x, torch.float32, (32, 64), case_dir, "eager", False
	)
	graph_out = run_cpp_kw_run(
		case_dir / "pkg_reuse", x, torch.float32, (32, 64), case_dir, "graph", True
	)
	assert_bit_exact("fanout_view_reuse reuse vs kw-run eager", outputs["reuse"], eager_out)
	assert_bit_exact("fanout_view_reuse kw-run eager vs cuda-graph", eager_out, graph_out)


def test_3d_fp16_two_layer_mlp_workspace_and_graph() -> None:
	torch.manual_seed(4123)
	case_dir = WORK_ROOT / "mlp_3d_fp16"
	raw_dir = case_dir / "weights_raw"
	raw_dir.mkdir(parents=True, exist_ok=True)

	x = (torch.randn(2, 17, 64, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	w0 = (torch.randn(128, 64, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	w1 = (torch.randn(64, 128, device="cuda", dtype=torch.float16) * 0.25).contiguous()
	w0_np = np.frombuffer(w0.cpu().view(torch.uint8).numpy().tobytes(), dtype=np.dtype("<f2")).reshape(128, 64)
	w1_np = np.frombuffer(w1.cpu().view(torch.uint8).numpy().tobytes(), dtype=np.dtype("<f2")).reshape(64, 128)
	save_array_bin(w0_np, raw_dir / "weight_0000.bin", "f16")
	save_array_bin(w1_np, raw_dir / "weight_0001.bin", "f16")

	mlir_path = case_dir / "model.mlir"
	mlir_path.write_text(
		"""module {
	kw.weight @w0 : tensor<128x64xf16> {layout = "NK", source = "weight_0000", transform = "none"}
	kw.weight @w1 : tensor<64x128xf16> {layout = "NK", source = "weight_0001", transform = "none"}

	func.func @forward(%x: tensor<2x17x64xf16>) -> tensor<2x17x64xf16> {
		%x2d = kw.reshape %x : tensor<2x17x64xf16> -> tensor<34x64xf16>
		%w0 = kw.get_weight @w0 : tensor<128x64xf16>
		%mm0 = kw.matmul %x2d, %w0 {transpose_b = true} : (tensor<34x64xf16>, tensor<128x64xf16>) -> tensor<34x128xf32>
		%r0 = kw.reshape %mm0 : tensor<34x128xf32> -> tensor<2x17x128xf32>
		%relu0 = kw.relu %r0 : tensor<2x17x128xf32> -> tensor<2x17x128xf32>
		%c0 = kw.cast %relu0 : tensor<2x17x128xf32> -> tensor<2x17x128xf16>
		%c0_2d = kw.reshape %c0 : tensor<2x17x128xf16> -> tensor<34x128xf16>
		%w1 = kw.get_weight @w1 : tensor<64x128xf16>
		%mm1 = kw.matmul %c0_2d, %w1 {transpose_b = true} : (tensor<34x128xf16>, tensor<64x128xf16>) -> tensor<34x64xf32>
		%c1 = kw.cast %mm1 : tensor<34x64xf32> -> tensor<34x64xf16>
		%y = kw.reshape %c1 : tensor<34x64xf16> -> tensor<2x17x64xf16>
		return %y : tensor<2x17x64xf16>
	}
}
""",
		encoding="utf-8",
	)

	h = torch.relu(F.linear(x.float(), w0.float())).half()
	ref = F.linear(h.float(), w1.float()).half().contiguous()

	outputs = {}
	ws_stats = {}
	for mode in ("none", "linear", "reuse"):
		pkg_dir = case_dir / f"pkg_{mode}"
		ir_dir = case_dir / f"ir_{mode}"
		rt_text = compile_kw_mlir(mlir_path, pkg_dir, ir_dir, mode, weights_raw_dir=raw_dir, prepack=True)
		ws_stats[mode] = parse_ws_info(rt_text)
		outputs[mode] = KwModelRunner(pkg_dir, device="cuda").run(x)

	lin_ws, _, lin_dyn = ws_stats["linear"]
	reuse_ws, _, reuse_dyn = ws_stats["reuse"]
	assert lin_dyn == 0 and reuse_dyn == 0, f"Unexpected dynamic allocs: linear={lin_dyn}, reuse={reuse_dyn}"
	assert lin_ws == 56576, f"Expected linear workspace_bytes=56576, got {lin_ws}"
	assert reuse_ws == 34816, f"Expected reuse workspace_bytes=34816, got {reuse_ws}"
	ratio = (lin_ws - reuse_ws) * 100.0 / lin_ws

	torch.testing.assert_close(outputs["reuse"].float(), ref.float(), atol=5e-3, rtol=5e-3)
	max_abs = float((outputs["reuse"].float() - ref.float()).abs().max().item())
	print(f"[PASS] {'mlp_3d_fp16 reuse vs torch':<54s} {lin_ws}->{reuse_ws}B ({ratio:.2f}%) max_abs={max_abs:.3e}")

	assert_bit_exact("mlp_3d_fp16 none vs reuse", outputs["none"], outputs["reuse"])
	assert_bit_exact("mlp_3d_fp16 linear vs reuse", outputs["linear"], outputs["reuse"])

	eager_out = run_cpp_kw_run(
		case_dir / "pkg_reuse", x, torch.float16, (2, 17, 64), case_dir, "eager", False
	)
	graph_out = run_cpp_kw_run(
		case_dir / "pkg_reuse", x, torch.float16, (2, 17, 64), case_dir, "graph", True
	)
	assert_bit_exact("mlp_3d_fp16 reuse vs kw-run eager", outputs["reuse"], eager_out)
	assert_bit_exact("mlp_3d_fp16 kw-run eager vs cuda-graph", eager_out, graph_out)


def main() -> None:
	test_chained_view_overlap_protection()
	test_fanout_view_overlap_and_reuse_e2e()
	test_3d_fp16_two_layer_mlp_workspace_and_graph()
	print("All KernelWeave V4.1.2 alias-aware static memory planning E2E tests passed!")


if __name__ == "__main__":
	main()
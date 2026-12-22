#!/usr/bin/env python3
"""KernelWeave V3.1 静态显存规划、8 参数 Workspace C ABI 与双 Runner 版本校验真机 E2E 测试。"""

import ctypes
import json
import pathlib
import shutil
import subprocess
import sys

import torch
import torch.nn as nn

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from frontend.export_fx import export_fx_to_kw  # noqa: E402
from tools.kw_py_runner import KwModelRunner, KwTensorDesc, KwWeightTable, _make_tensor_desc  # noqa: E402


WORK_ROOT = KW_ROOT / "build" / "e2e" / "v3_1_workspace"


def compile_with_kwc(
	mlir_path: pathlib.Path,
	weights_raw_dir: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
	plan_mode: str,
	prepack: bool = True,
	fuse: bool = True,
) -> None:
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
		f"--plan-memory-mode={plan_mode}",
	]
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"kwc.py failed (mode={plan_mode}, rc={proc.returncode}):\n"
			f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)


def assert_bit_exact(label: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
	a = actual.detach().float().cpu()
	e = expected.detach().float().cpu()
	if not torch.isfinite(a).all() or not torch.isfinite(e).all():
		raise AssertionError(f"[FAIL] {label}: non-finite values detected!")
	max_abs = float((a - e).abs().max().item())
	if max_abs != 0.0:
		raise AssertionError(f"[FAIL] {label}: max_abs_err={max_abs:.3e} != 0.0")
	print(f"[PASS] {label:<46s} max_abs_err={max_abs:.3e}")


def test_fp16_mlp_memory_plan_modes() -> pathlib.Path:
	torch.manual_seed(3101)
	model = nn.Sequential(
		nn.Linear(128, 256),
		nn.ReLU(),
		nn.Linear(256, 64),
	).cuda().half().eval()
	with torch.no_grad():
		for p in model.parameters():
			p.mul_(0.5)
	x = (torch.randn(128, 128, device="cuda", dtype=torch.float16) * 0.25).contiguous()

	case_dir = WORK_ROOT / "fp16_mlp_128"
	mlir_path, raw_dir = export_fx_to_kw(model, x, case_dir / "fx_out")

	expected = {
		"none": (0, 4),
		"linear": (360448, 0),
		"reuse": (262144, 0),
	}
	outputs = {}
	for mode, (exp_ws, exp_dyn) in expected.items():
		pkg_dir = case_dir / f"pkg_{mode}"
		ir_dir = case_dir / f"ir_{mode}"
		compile_with_kwc(mlir_path, raw_dir, pkg_dir, ir_dir, plan_mode=mode)

		manifest = json.loads((pkg_dir / "weights.json").read_text(encoding="utf-8"))
		assert manifest["abi_version"] == 2, f"Unexpected abi_version: {manifest['abi_version']}"
		assert manifest["memory_plan_mode"] == mode
		assert manifest["workspace_bytes"] == exp_ws, f"{mode}: got {manifest['workspace_bytes']}, expected {exp_ws}"
		assert manifest["dynamic_allocs"] == exp_dyn, f"{mode}: got {manifest['dynamic_allocs']}, expected {exp_dyn}"
		print(f"[PASS] manifest[{mode}] ws={exp_ws} B dyn_allocs={exp_dyn}")

		runner = KwModelRunner(pkg_dir, device="cuda")
		# 校验构造函数最终生效的 ctypes 签名，防止重复绑定覆盖回旧版 6 参数 ABI。
		assert runner._forward_fn.argtypes == [
			ctypes.POINTER(KwTensorDesc), ctypes.c_int32,
			ctypes.POINTER(KwTensorDesc), ctypes.c_int32,
			ctypes.POINTER(KwWeightTable),
			ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
		], f"Unexpected argtypes: {runner._forward_fn.argtypes}"
		assert runner._forward_fn.restype is ctypes.c_int32
		outputs[mode] = runner.run(x)

	assert_bit_exact("fp16_mlp_128 linear vs none", outputs["linear"], outputs["none"])
	assert_bit_exact("fp16_mlp_128 reuse vs none", outputs["reuse"], outputs["none"])

	# 交叉验证 reuse 模式下 Python ctypes 与纯 C++ kw-run 输出逐字节一致。
	in_bin = case_dir / "x.bin"
	out_bin = case_dir / "cpp_reuse_out.bin"
	in_bin.write_bytes(x.cpu().view(torch.uint8).numpy().tobytes())
	subprocess.run(
		[
			str(KW_ROOT / "build" / "runtime" / "kw-run"),
			"--model-dir", str(case_dir / "pkg_reuse"),
			"--input", str(in_bin),
			"--output", str(out_bin),
			"--warmup", "2", "--iters", "5", "--rounds", "1",
		],
		check=True,
		stdout=subprocess.PIPE,
	)
	cpp_raw = torch.frombuffer(bytearray(out_bin.read_bytes()), dtype=torch.float32).reshape(128, 64)
	assert_bit_exact("fp16_mlp_128 reuse py_runner vs C++ kw-run", outputs["reuse"], cpp_raw)

	return case_dir / "pkg_reuse"


def test_zero_alloc_reuse_model() -> None:
	torch.manual_seed(3102)
	model = nn.Linear(128, 64, bias=False).cuda().half().eval()
	x = (torch.randn(64, 128, device="cuda", dtype=torch.float16) * 0.25).contiguous()

	case_dir = WORK_ROOT / "fp16_linear_nobias"
	mlir_path, raw_dir = export_fx_to_kw(model, x, case_dir / "fx_out")
	pkg_dir = case_dir / "pkg_reuse"
	compile_with_kwc(mlir_path, raw_dir, pkg_dir, case_dir / "ir_reuse", plan_mode="reuse")

	manifest = json.loads((pkg_dir / "weights.json").read_text(encoding="utf-8"))
	assert manifest["workspace_bytes"] == 0 and manifest["dynamic_allocs"] == 0
	runner = KwModelRunner(pkg_dir, device="cuda")
	out = runner.run(x)
	assert out.shape == (64, 64) and torch.isfinite(out).all()
	print("[PASS] zero_alloc_reuse_model (ws=0, dyn_allocs=0)")


def test_workspace_entry_abi_guards(reuse_pkg: pathlib.Path) -> None:
	runner = KwModelRunner(reuse_pkg, device="cuda")
	x = torch.zeros(128, 128, device="cuda", dtype=torch.float16)
	out = torch.empty(128, 64, device="cuda", dtype=torch.float32)

	in_descs = (KwTensorDesc * 1)(_make_tensor_desc(x.data_ptr(), "f16", x.shape))
	out_descs = (KwTensorDesc * 1)(_make_tensor_desc(out.data_ptr(), "f32", out.shape))
	stream = torch.cuda.current_stream()

	valid_ptr = runner._workspace_ptr
	req_bytes = runner.workspace_bytes

	bad_calls = [
		("null_workspace", 0, req_bytes),
		("too_small_workspace", valid_ptr, req_bytes - 256),
		("negative_workspace_bytes", valid_ptr, -1),
		("unaligned_workspace", valid_ptr + 16, req_bytes),
	]
	for label, ptr_val, bytes_val in bad_calls:
		rc = int(
			runner._forward_fn(
				in_descs, 1, out_descs, 1,
				ctypes.byref(runner._weight_table),
				ctypes.c_void_p(ptr_val),
				ctypes.c_int64(bytes_val),
				ctypes.c_void_p(stream.cuda_stream),
			)
		)
		assert rc == 1, f"[FAIL] {label}: expected KW_ERR_INVALID_ARG (1), got {rc}"
		print(f"[PASS] abi_guard_{label} -> KW_ERR_INVALID_ARG (1)")


def test_abi_version_rejection(reuse_pkg: pathlib.Path) -> None:
	bad_pkg = WORK_ROOT / "pkg_bad_abi"
	if bad_pkg.exists():
		shutil.rmtree(bad_pkg)
	shutil.copytree(reuse_pkg, bad_pkg)

	manifest_path = bad_pkg / "weights.json"
	manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
	manifest["abi_version"] = 1
	manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

	try:
		KwModelRunner(bad_pkg, device="cuda")
		raise AssertionError("Expected RuntimeError for old abi_version=1 in KwModelRunner")
	except RuntimeError as ex:
		assert "ABI version" in str(ex)
		print("[PASS] py_runner_reject_abi_version_1")

	proc = subprocess.run(
		[
			str(KW_ROOT / "build" / "runtime" / "kw-run"),
			"--model-dir", str(bad_pkg),
			"--warmup", "0", "--iters", "0",
		],
		stdout=subprocess.PIPE,
		stderr=subprocess.PIPE,
		text=True,
	)
	assert proc.returncode != 0 and "ABI version" in proc.stderr
	print("[PASS] kw_run_reject_abi_version_1")

def test_cuda_graph_replay_and_guards() -> None:
	mlp_dir = WORK_ROOT / "fp16_mlp_128"
	in_bin = mlp_dir / "x.bin"
	eager_out_bin = mlp_dir / "cpp_reuse_out.bin"
	graph_out_bin = mlp_dir / "cpp_graph_out.bin"

	# 1. fp16_mlp_128 reuse + --cuda-graph：验证真实回放输出与普通 reuse 逐字节一致。
	proc_graph = subprocess.run(
		[
			str(KW_ROOT / "build" / "runtime" / "kw-run"),
			"--model-dir", str(mlp_dir / "pkg_reuse"),
			"--input", str(in_bin),
			"--output", str(graph_out_bin),
			"--warmup", "2", "--iters", "5", "--rounds", "1",
			"--cuda-graph",
		],
		check=True,
		stdout=subprocess.PIPE,
		text=True,
	)
	assert "graph=1" in proc_graph.stdout
	eager_raw = torch.frombuffer(bytearray(eager_out_bin.read_bytes()), dtype=torch.float32).reshape(128, 64)
	graph_raw = torch.frombuffer(bytearray(graph_out_bin.read_bytes()), dtype=torch.float32).reshape(128, 64)
	assert_bit_exact("fp16_mlp_128 cuda_graph vs reuse eager", graph_raw, eager_raw)

	# 2. 零中间缓冲单层静态 GEMM（ws=0, dyn_allocs=0）必须允许 --cuda-graph 捕获。
	subprocess.run(
		[
			str(KW_ROOT / "build" / "runtime" / "kw-run"),
			"--model-dir", str(WORK_ROOT / "fp16_linear_nobias" / "pkg_reuse"),
			"--warmup", "1", "--iters", "3", "--rounds", "1",
			"--cuda-graph",
		],
		check=True,
		stdout=subprocess.PIPE,
	)
	print("[PASS] cuda_graph_allow_zero_alloc_static_model")

	# 3. 动态分配模式（mode=none, dyn_allocs=4）必须被准入护栏拒绝。
	proc_bad = subprocess.run(
		[
			str(KW_ROOT / "build" / "runtime" / "kw-run"),
			"--model-dir", str(mlp_dir / "pkg_none"),
			"--warmup", "0", "--iters", "0",
			"--cuda-graph",
		],
		stdout=subprocess.PIPE,
		stderr=subprocess.PIPE,
		text=True,
	)
	assert proc_bad.returncode != 0 and "Cannot enable --cuda-graph" in proc_bad.stderr
	print("[PASS] cuda_graph_reject_dynamic_mode")

def main() -> int:
	WORK_ROOT.mkdir(parents=True, exist_ok=True)
	reuse_pkg = test_fp16_mlp_memory_plan_modes()
	test_zero_alloc_reuse_model()
	test_workspace_entry_abi_guards(reuse_pkg)
	test_abi_version_rejection(reuse_pkg)
	test_cuda_graph_replay_and_guards()
	print("All KernelWeave V3.1 static workspace & ABI E2E tests passed!")
	return 0


if __name__ == "__main__":
	sys.exit(main())
#!/usr/bin/env python3
"""KernelWeave V3.2 多分支 SwiGLU FFN + Residual 与 3 路 Softmax 真机 E2E 验收测试。"""

import json
import pathlib
import subprocess
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from frontend.export_fx import export_fx_to_kw  # noqa: E402
from tools.kw_py_runner import KwModelRunner  # noqa: E402


WORK_ROOT = KW_ROOT / "build" / "e2e" / "v3_2_multibranch"


def compile_with_kwc(
	mlir_path: pathlib.Path,
	weights_raw_dir: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
	plan_mode: str = "reuse",
	prepack: bool = True,
	fuse_bias_relu: bool = False,
	fuse_silu_mul: bool = True,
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
		"--fuse-bias-relu" if fuse_bias_relu else "--no-fuse-bias-relu",
		"--fuse-silu-mul" if fuse_silu_mul else "--no-fuse-silu-mul",
		f"--plan-memory-mode={plan_mode}",
	]
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"kwc.py failed (mode={plan_mode}, fuse_silu_mul={fuse_silu_mul}, rc={proc.returncode}):\n"
			f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)


def run_cpp_kw_run(
	pkg_dir: pathlib.Path,
	x: torch.Tensor,
	out_dtype: torch.dtype,
	out_shape: tuple,
	work_dir: pathlib.Path,
	cuda_graph: bool = False,
) -> torch.Tensor:
	in_bin = work_dir / "x.bin"
	out_bin = work_dir / ("cpp_graph_out.bin" if cuda_graph else "cpp_eager_out.bin")
	in_bin.write_bytes(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())

	cmd = [
		str(KW_ROOT / "build" / "runtime" / "kw-run"),
		"--model-dir", str(pkg_dir),
		"--input", str(in_bin),
		"--output", str(out_bin),
		"--warmup", "2", "--iters", "5", "--rounds", "1",
	]
	if cuda_graph:
		cmd.append("--cuda-graph")
	proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if cuda_graph and "graph=1" not in proc.stdout:
		raise AssertionError(f"Expected graph=1 in kw-run output, got:\n{proc.stdout}")
	return torch.frombuffer(bytearray(out_bin.read_bytes()), dtype=out_dtype).reshape(*out_shape)


def assert_close(label: str, actual: torch.Tensor, expected: torch.Tensor, tol: float) -> float:
	a = actual.detach().float().cpu()
	e = expected.detach().float().cpu()
	if not torch.isfinite(a).all() or not torch.isfinite(e).all():
		raise AssertionError(f"[FAIL] {label}: non-finite values detected!")
	max_abs = float((a - e).abs().max().item())
	if max_abs > tol:
		raise AssertionError(f"[FAIL] {label}: max_abs_err={max_abs:.3e} > tol={tol:.1e}")
	print(f"[PASS] {label:<48s} max_abs_err={max_abs:.3e} (tol={tol:.1e})")
	return max_abs


def assert_bit_exact(label: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
	assert_close(label, actual, expected, 0.0)


class SwiGLUFFNResidual(nn.Module):
	def __init__(self, dim: int, hidden_dim: int) -> None:
		super().__init__()
		self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
		self.w_up = nn.Linear(dim, hidden_dim, bias=False)
		self.w_down = nn.Linear(hidden_dim, dim, bias=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		gate = self.w_gate(x)
		up = self.w_up(x)
		h = F.silu(gate) * up
		return x + self.w_down(h)


class SwiGLUSwapped(nn.Module):
	def __init__(self, dim: int, hidden_dim: int) -> None:
		super().__init__()
		self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
		self.w_up = nn.Linear(dim, hidden_dim, bias=False)
		self.act = nn.SiLU()
		self.w_down = nn.Linear(hidden_dim, dim, bias=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# 刻意把 silu(gate) 放在乘法右操作数，验证交换律融合。
		h = self.w_up(x) * self.act(self.w_gate(x))
		return self.w_down(h)


def precision_matched_swiglu_res_ref(model: SwiGLUFFNResidual, x: torch.Tensor) -> torch.Tensor:
	gate = F.linear(x.float(), model.w_gate.weight.float(), None)
	up = F.linear(x.float(), model.w_up.weight.float(), None)
	h = F.silu(gate) * up
	h16 = h.half()
	down = F.linear(h16.float(), model.w_down.weight.float(), None)
	return x.float() + down


def test_swiglu_ffn_residual_e2e() -> None:
	torch.manual_seed(3201)
	model = SwiGLUFFNResidual(128, 256).cuda().half().eval()
	with torch.no_grad():
		for p in model.parameters():
			p.mul_(0.5)
	x = (torch.randn(128, 128, device="cuda", dtype=torch.float16) * 0.25).contiguous()

	case_dir = WORK_ROOT / "swiglu_ffn_res_128"
	mlir_path, raw_dir = export_fx_to_kw(model, x, case_dir / "fx_out")

	configs = [
		("none", True, 0, 6),
		("linear", True, 589824, 0),
		("reuse", True, 393216, 0),
		("reuse_unfused", False, 393216, 0),
	]
	outputs = {}
	for tag, fuse_sm, exp_ws, exp_dyn in configs:
		plan_mode = "none" if tag == "none" else ("linear" if tag == "linear" else "reuse")
		pkg_dir = case_dir / f"pkg_{tag}"
		ir_dir = case_dir / f"ir_{tag}"
		compile_with_kwc(mlir_path, raw_dir, pkg_dir, ir_dir, plan_mode=plan_mode, fuse_silu_mul=fuse_sm)

		manifest = json.loads((pkg_dir / "weights.json").read_text(encoding="utf-8"))
		assert manifest["abi_version"] == 2
		assert manifest["workspace_bytes"] == exp_ws, f"{tag}: ws={manifest['workspace_bytes']} != {exp_ws}"
		assert manifest["dynamic_allocs"] == exp_dyn, f"{tag}: dyn={manifest['dynamic_allocs']} != {exp_dyn}"

		rt_ir = (ir_dir / "model.kw_rt.mlir").read_text(encoding="utf-8")
		if fuse_sm:
			assert "kw_rt.silu_mul" in rt_ir, f"{tag}: expected kw_rt.silu_mul"
			if tag == "reuse":
				# 确认终结 kw_rt.add 直写 %out，没有退化成额外 kw_rt.cast 拷贝。
				tail = rt_ir.split("kw_rt.add", 1)[1]
				assert "kw_rt.cast" not in tail, "Unexpected trailing kw_rt.cast after kw_rt.add"
		else:
			assert "kw_rt.silu " in rt_ir and "kw_rt.mul " in rt_ir
			assert "kw_rt.silu_mul" not in rt_ir

		outputs[tag] = KwModelRunner(pkg_dir, device="cuda").run(x)
		print(f"[PASS] manifest[{tag}] ws={exp_ws} B dyn_allocs={exp_dyn}")

	ratio = 1.0 - 393216.0 / 589824.0
	print(f"[INFO] swiglu_ffn_res_128 workspace compression: 589824 -> 393216 B ({ratio * 100:.2f}%)")

	with torch.no_grad():
		ref1 = precision_matched_swiglu_res_ref(model, x)
		ref2 = model(x).float()

	assert_bit_exact("swiglu linear vs none", outputs["linear"], outputs["none"])
	assert_bit_exact("swiglu reuse vs none", outputs["reuse"], outputs["none"])
	assert_bit_exact("swiglu reuse fused vs unfused", outputs["reuse"], outputs["reuse_unfused"])
	assert_close("swiglu reuse vs Ref1 (precision-matched)", outputs["reuse"], ref1, 2e-3)
	assert_close("swiglu reuse vs Ref2 (native nn.Module)", outputs["reuse"], ref2, 5e-3)

	cpp_eager = run_cpp_kw_run(case_dir / "pkg_reuse", x, torch.float32, (128, 128), case_dir, cuda_graph=False)
	cpp_graph = run_cpp_kw_run(case_dir / "pkg_reuse", x, torch.float32, (128, 128), case_dir, cuda_graph=True)
	assert_bit_exact("swiglu py_runner vs C++ kw-run (reuse)", outputs["reuse"], cpp_eager)
	assert_bit_exact("swiglu C++ cuda_graph vs eager (reuse)", cpp_graph, cpp_eager)

	# 交换律融合验证：up * nn.SiLU()(gate)
	torch.manual_seed(3202)
	swapped = SwiGLUSwapped(128, 256).cuda().half().eval()
	with torch.no_grad():
		for p in swapped.parameters():
			p.mul_(0.5)
	sw_dir = WORK_ROOT / "swiglu_swapped"
	sw_mlir, sw_raw = export_fx_to_kw(swapped, x, sw_dir / "fx_out")
	compile_with_kwc(sw_mlir, sw_raw, sw_dir / "pkg_reuse", sw_dir / "ir_reuse", plan_mode="reuse", fuse_silu_mul=True)
	sw_ir = (sw_dir / "ir_reuse" / "model.kw_rt.mlir").read_text(encoding="utf-8")
	assert "kw_rt.silu_mul" in sw_ir, "Expected commutative kw_rt.silu_mul fusion"
	sw_out = KwModelRunner(sw_dir / "pkg_reuse", device="cuda").run(x)
	with torch.no_grad():
		sw_gate = F.linear(x.float(), swapped.w_gate.weight.float(), None)
		sw_up = F.linear(x.float(), swapped.w_up.weight.float(), None)
		sw_ref = F.linear((sw_up * F.silu(sw_gate)).half().float(), swapped.w_down.weight.float(), None)
	assert_close("swiglu swapped commutative vs Ref1", sw_out, sw_ref, 2e-3)


def test_linear_softmax_e2e() -> None:
	class LinearSoftmaxMod(nn.Module):
		def __init__(self, in_dim: int, out_dim: int) -> None:
			super().__init__()
			self.fc = nn.Linear(in_dim, out_dim, bias=False)
			self.sm = nn.Softmax(dim=-1)

		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return self.sm(self.fc(x))

	class LinearSoftmaxOnline(nn.Module):
		def __init__(self, in_dim: int, out_dim: int) -> None:
			super().__init__()
			self.fc = nn.Linear(in_dim, out_dim, bias=False)

		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return F.softmax(self.fc(x), dim=-1)

	class LinearSoftmaxF16(nn.Module):
		def __init__(self, in_dim: int, out_dim: int) -> None:
			super().__init__()
			self.fc = nn.Linear(in_dim, out_dim, bias=False)

		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return F.softmax(self.fc(x).half(), dim=-1)

	cases = [
		("softmax_fp32_block_259", LinearSoftmaxMod(128, 259), 37, 259, torch.float32, 38400, 1e-5),
		("softmax_fp32_online_2048", LinearSoftmaxOnline(128, 2048), 32, 2048, torch.float32, 262144, 1e-5),
		("softmax_fp16_block_1027", LinearSoftmaxF16(128, 1027), 37, 1027, torch.float16, None, 5e-3),
	]

	for idx, (label, mod, m_dim, n_dim, out_dt, exp_ws, sum_tol) in enumerate(cases):
		torch.manual_seed(3210 + idx)
		mod = mod.cuda().half().eval()
		x = (torch.randn(m_dim, 128, device="cuda", dtype=torch.float16) * 0.25).contiguous()
		c_dir = WORK_ROOT / label
		mlir_p, raw_d = export_fx_to_kw(mod, x, c_dir / "fx_out")
		pkg_dir = c_dir / "pkg_reuse"
		ir_dir = c_dir / "ir_reuse"
		compile_with_kwc(mlir_p, raw_d, pkg_dir, ir_dir, plan_mode="reuse", fuse_silu_mul=True)

		manifest = json.loads((pkg_dir / "weights.json").read_text(encoding="utf-8"))
		assert manifest["dynamic_allocs"] == 0
		if exp_ws is not None:
			assert manifest["workspace_bytes"] == exp_ws, f"{label}: ws={manifest['workspace_bytes']} != {exp_ws}"

		rt_ir = (ir_dir / "model.kw_rt.mlir").read_text(encoding="utf-8")
		tail = rt_ir.split("kw_rt.softmax", 1)[1]
		assert "kw_rt.cast" not in tail, f"{label}: unexpected trailing kw_rt.cast after kw_rt.softmax"

		kw_out = KwModelRunner(pkg_dir, device="cuda").run(x)
		with torch.no_grad():
			logits = F.linear(x.float(), mod.fc.weight.float(), None)
			if out_dt == torch.float16:
				ref = F.softmax(logits.half().float(), dim=-1).half()
			else:
				ref = F.softmax(logits, dim=-1)
		assert_close(f"{label} vs Ref1", kw_out, ref, 2e-3)

		row_sum_err = float((kw_out.float().sum(dim=-1) - 1.0).abs().max().item())
		assert row_sum_err <= sum_tol, f"{label}: row_sum_err={row_sum_err:.3e} > {sum_tol:.1e}"

		cpp_eager = run_cpp_kw_run(pkg_dir, x, out_dt, (m_dim, n_dim), c_dir, cuda_graph=False)
		cpp_graph = run_cpp_kw_run(pkg_dir, x, out_dt, (m_dim, n_dim), c_dir, cuda_graph=True)
		assert_bit_exact(f"{label} cuda_graph vs eager", cpp_graph, cpp_eager)
		assert_bit_exact(f"{label} py_runner vs C++ kw-run", kw_out, cpp_eager)


def test_v3_2_frontend_negative_guards() -> None:
	class BroadcastMul(nn.Module):
		def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
			return a * b

	class ScalarMul(nn.Module):
		def forward(self, x: torch.Tensor) -> torch.Tensor:
			return x * 0.5

	neg_cases = [
		("broadcast_mul", BroadcastMul(), (torch.randn(16, 64), torch.randn(64))),
		("scalar_mul", ScalarMul(), torch.randn(16, 64)),
		("softmax_dim0", nn.Softmax(dim=0), torch.randn(16, 64)),
		("softmax_3d", nn.Softmax(dim=-1), torch.randn(2, 16, 64)),
	]
	for label, mod, ex_in in neg_cases:
		try:
			export_fx_to_kw(mod.eval(), ex_in, WORK_ROOT / f"neg_{label}")
			raise AssertionError(f"Expected ValueError for negative case '{label}'")
		except ValueError:
			print(f"[PASS] frontend_reject_{label}")


def main() -> int:
	WORK_ROOT.mkdir(parents=True, exist_ok=True)
	test_swiglu_ffn_residual_e2e()
	test_linear_softmax_e2e()
	test_v3_2_frontend_negative_guards()
	print("All KernelWeave V3.2 multi-branch SwiGLU & Softmax E2E tests passed!")
	return 0


if __name__ == "__main__":
	sys.exit(main())
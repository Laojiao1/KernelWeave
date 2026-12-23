#!/usr/bin/env python3
"""KernelWeave V3.4 Step 2：KW-V2-Eager vs KW-V3-Graph vs PyTorch-Eager vs PyTorch-Graph 整图对标。"""

import argparse
import csv
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from frontend.export_fx import export_fx_to_kw  # noqa: E402


KW_RUN = KW_ROOT / "build" / "runtime" / "kw-run"
WORK_ROOT = KW_ROOT / "build" / "ablation_v3_4" / "e2e"
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"

KW_RUN_RE = re.compile(
	r"plan=([a-z]+)\s+graph=(\d+)\s+ws=(\d+)\s+B\s+gpu_used_mib=([0-9.]+)\s+out_bytes=\d+\s+"
	r"avg_gpu=([0-9.]+)\s+ms\s+\([0-9.]+\s+us,\s+median=([0-9.]+)\s+ms,\s+"
	r"min=([0-9.]+)\s+ms,\s+max=([0-9.]+)\s+ms"
)
KW_RT_COMPUTE_RE = re.compile(
	r"\bkw_rt\.(gemm|bias_add|relu|cast|bias_relu|bias_relu_cast|silu|mul|add|silu_mul|softmax)\b"
)

VARIANTS = ["kw_v2_eager", "kw_v3_graph", "pytorch_eager", "pytorch_graph"]
INNER_ROUNDS = 7
DEFAULT_REPEATS = 8   # 4 变体循环轮换 8 轮，每个变体在每个位置恰好出现 2 次。
TIE_ABS_US = 0.3      # 沿用 V3.3 工程平局容差：max(0.3 us, 3% * min(a, b))。
TIE_REL = 0.03
STABLE_MIN_WINS = 6   # 预注册工程稳定性阈值：8 轮中同向明确胜出 >= 6 轮。


class SwiGLUFFNResidual(nn.Module):
	def __init__(self, dim: int, hidden_dim: int) -> None:
		super().__init__()
		self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
		self.w_up = nn.Linear(dim, hidden_dim, bias=False)
		self.w_down = nn.Linear(hidden_dim, dim, bias=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		gate = self.w_gate(x)
		up = self.w_up(x)
		return x + self.w_down(F.silu(gate) * up)


class LinearSoftmaxOnline(nn.Module):
	def __init__(self, in_dim: int, out_dim: int) -> None:
		super().__init__()
		self.fc = nn.Linear(in_dim, out_dim, bias=False)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return F.softmax(self.fc(x), dim=-1)


# 使用延迟工厂函数，确保模型构造前已设置对应随机种子，杜绝提前初始化导致的跨进程权重漂移。
MODEL_SPECS: Dict[str, Tuple[Callable[[], nn.Module], Tuple[int, ...], int, int, int]] = {
	"mlp_small": (
		lambda: nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 64)),
		(128, 128), 50, 200, 3411,
	),
	"mlp_odd": (
		lambda: nn.Sequential(nn.Linear(131, 259), nn.ReLU(), nn.Linear(259, 67)),
		(37, 131), 50, 200, 3412,
	),
	"mlp_512": (
		lambda: nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512)),
		(512, 512), 50, 200, 3413,
	),
	"linear_2048": (
		lambda: nn.Sequential(nn.Linear(2048, 2048), nn.ReLU()),
		(2048, 2048), 10, 40, 3414,
	),
	"swiglu_ffn_res": (
		lambda: SwiGLUFFNResidual(128, 256),
		(128, 128), 50, 200, 3415,
	),
	"linear_softmax_2048": (
		lambda: LinearSoftmaxOnline(512, 2048),
		(32, 512), 50, 200, 3416,
	),
}


def hash_tensor_bytes(t: torch.Tensor) -> str:
	raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
	return hashlib.sha256(raw).hexdigest()


def hash_model_and_input(model: nn.Module, x: torch.Tensor) -> Tuple[str, str]:
	h_w = hashlib.sha256()
	for name, param in model.named_parameters():
		h_w.update(name.encode("utf-8"))
		raw = param.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
		h_w.update(len(raw).to_bytes(8, byteorder="little"))
		h_w.update(raw)
	return h_w.hexdigest(), hash_tensor_bytes(x)


def build_single_model_and_input(
	name: str,
) -> Tuple[str, nn.Module, torch.Tensor, Tuple[int, ...], int, int, int, str, str]:
	if name not in MODEL_SPECS:
		raise ValueError(f"Unknown model name: {name}")
	factory, in_shape, warmup, iters, seed = MODEL_SPECS[name]

	# 先设种子再构造 nn.Module，确保 CPU/CUDA 初始权重完全由 seed 决定。
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	mod = factory().cuda().half().eval()
	with torch.no_grad():
		for p in mod.parameters():
			p.mul_(0.25)

	# 输入张量使用独立派生种子 seed + 100，保证与模型结构构造顺序完全解耦。
	torch.manual_seed(seed + 100)
	torch.cuda.manual_seed_all(seed + 100)
	x = (torch.randn(*in_shape, device="cuda", dtype=torch.float16) * 0.25).contiguous()

	w_sha, x_sha = hash_model_and_input(mod, x)
	return name, mod, x, in_shape, warmup, iters, seed, w_sha, x_sha


def build_models() -> List[Tuple[str, nn.Module, torch.Tensor, Tuple[int, ...], int, int, int, str, str]]:
	return [build_single_model_and_input(name) for name in MODEL_SPECS]


def count_paired_wlt(a_list: List[float], b_list: List[float]) -> Tuple[int, int, int]:
	wins = losses = ties = 0
	for a, b in zip(a_list, b_list):
		tol = max(TIE_ABS_US, TIE_REL * min(a, b))
		if abs(a - b) <= tol:
			ties += 1
		elif a < b:
			wins += 1
		else:
			losses += 1
	return wins, losses, ties


def run_cmd(cmd: List[str]) -> str:
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
			f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)
	return proc.stdout


def compile_kw_pkg(
	mlir_path: pathlib.Path,
	raw_dir: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
	plan_mode: str,
	fuse_silu_mul: bool,
) -> Dict[str, object]:
	# 遵守 V3.3 收口定稿：默认策略保持 work，BiasReLUCast 保持默认关闭。
	cmd = [
		"/bin/bash", str(KW_ROOT / "scripts" / "01_env.sh"),
		"python3", str(KW_ROOT / "tools" / "kwc.py"), str(mlir_path),
		"--weights-dir", str(raw_dir),
		"--out-dir", str(pkg_dir),
		"--dump-ir-dir", str(ir_dir),
		"--prepack",
		"--fuse-bias-relu",
		"--fuse-silu-mul" if fuse_silu_mul else "--no-fuse-silu-mul",
		"--no-fuse-bias-relu-cast",
		f"--plan-memory-mode={plan_mode}",
		"--gemm-policy=work",
	]
	run_cmd(cmd)
	manifest = json.loads((pkg_dir / "weights.json").read_text(encoding="utf-8"))
	kw_rt_text = (ir_dir / f"{mlir_path.stem}.kw_rt.mlir").read_text(encoding="utf-8")
	ops = KW_RT_COMPUTE_RE.findall(kw_rt_text)
	return {
		"pkg_dir": pkg_dir,
		"workspace_bytes": int(manifest["workspace_bytes"]),
		"dynamic_allocs": int(manifest["dynamic_allocs"]),
		"num_rt_ops": len(ops),
	}


def run_kw_run(
	pkg_dir: pathlib.Path,
	in_bin: pathlib.Path,
	out_bin: Optional[pathlib.Path],
	use_graph: bool,
	warmup: int,
	iters: int,
	rounds: int,
) -> Dict[str, float]:
	cmd = [
		str(KW_RUN),
		"--model-dir", str(pkg_dir),
		"--input", str(in_bin),
		"--warmup", str(warmup),
		"--iters", str(iters),
		"--rounds", str(rounds),
	]
	if use_graph:
		cmd.append("--cuda-graph")
	if out_bin is not None:
		cmd.extend(["--output", str(out_bin)])
	out = run_cmd(cmd)
	stat = KW_RUN_RE.search(out)
	if not stat:
		raise RuntimeError(f"Failed to parse kw-run output:\n{out}")
	return {
		"median_us": float(stat.group(6)) * 1000.0,
		"min_us": float(stat.group(7)) * 1000.0,
		"max_us": float(stat.group(8)) * 1000.0,
	}


def assert_bit_exact_bins(
	label: str,
	actual_bin: pathlib.Path,
	expected_bin: pathlib.Path,
	shape: Tuple[int, ...],
) -> torch.Tensor:
	raw_a = actual_bin.read_bytes()
	raw_e = expected_bin.read_bytes()
	expected_bytes = 4
	for d in shape:
		expected_bytes *= d
	if len(raw_a) != expected_bytes or len(raw_e) != expected_bytes:
		raise AssertionError(
			f"[FAIL] {label}: size mismatch actual={len(raw_a)} expected={len(raw_e)} need={expected_bytes}"
		)
	ta = torch.frombuffer(bytearray(raw_a), dtype=torch.float32).reshape(*shape)
	te = torch.frombuffer(bytearray(raw_e), dtype=torch.float32).reshape(*shape)
	if not torch.isfinite(ta).all() or not torch.isfinite(te).all():
		raise AssertionError(f"[FAIL] {label}: non-finite values detected!")
	# 直接按原始字节逐位比较，避免 +0.0/-0.0 等位模式差异被数值相等掩盖。
	if raw_a != raw_e:
		max_abs = float((ta - te).abs().max().item())
		raise AssertionError(f"[FAIL] {label}: raw bytes mismatch (max_abs_err={max_abs:.3e})")
	return ta


def measure_pytorch_eager(
	model: nn.Module,
	x: torch.Tensor,
	stream: torch.cuda.Stream,
	warmup: int,
	iters: int,
) -> Dict[str, float]:
	ev_s = torch.cuda.Event(enable_timing=True)
	ev_e = torch.cuda.Event(enable_timing=True)
	with torch.inference_mode(), torch.cuda.stream(stream):
		for _ in range(warmup):
			_ = model(x)
		stream.synchronize()

		round_us: List[float] = []
		for _ in range(INNER_ROUNDS):
			ev_s.record(stream)
			for _ in range(iters):
				_ = model(x)
			ev_e.record(stream)
			ev_e.synchronize()
			round_us.append((ev_s.elapsed_time(ev_e) * 1000.0) / float(iters))

	return {
		"median_us": statistics.median(round_us),
		"min_us": min(round_us),
		"max_us": max(round_us),
	}


def measure_pytorch_graph(
	model: nn.Module,
	x: torch.Tensor,
	stream: torch.cuda.Stream,
	ref_out: torch.Tensor,
	warmup: int,
	iters: int,
) -> Dict[str, float]:
	# PyTorch CUDA Graph 必须在非默认流上先预热再捕获，避免 cuBLAS 首次句柄初始化进入捕获区。
	stream.wait_stream(torch.cuda.current_stream())
	with torch.inference_mode(), torch.cuda.stream(stream):
		for _ in range(5):
			_ = model(x)
	torch.cuda.current_stream().wait_stream(stream)
	torch.cuda.synchronize()

	graph = torch.cuda.CUDAGraph()
	with torch.inference_mode(), torch.cuda.graph(graph, stream=stream):
		static_out = model(x)

	# 哨兵值覆写输出后真实回放，确保验证到的不是捕获前残留数据。
	with torch.inference_mode(), torch.cuda.stream(stream):
		static_out.fill_(-999.0)
		graph.replay()
		stream.synchronize()
		if not torch.isfinite(static_out.float()).all():
			raise RuntimeError("PyTorch CUDA Graph replay produced non-finite output!")
		if not torch.allclose(static_out.float(), ref_out.float(), atol=2e-3, rtol=2e-3):
			err = float((static_out.float() - ref_out.float()).abs().max().item())
			raise RuntimeError(f"PyTorch CUDA Graph replay mismatch: max_err={err:.3e}")

		ev_s = torch.cuda.Event(enable_timing=True)
		ev_e = torch.cuda.Event(enable_timing=True)
		for _ in range(warmup):
			graph.replay()
		stream.synchronize()

		round_us: List[float] = []
		for _ in range(INNER_ROUNDS):
			ev_s.record(stream)
			for _ in range(iters):
				graph.replay()
			ev_e.record(stream)
			ev_e.synchronize()
			round_us.append((ev_s.elapsed_time(ev_e) * 1000.0) / float(iters))

	return {
		"median_us": statistics.median(round_us),
		"min_us": min(round_us),
		"max_us": max(round_us),
	}


def write_csv(path: pathlib.Path, rows: List[Dict[str, object]]) -> None:
	with path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		writer.writeheader()
		writer.writerows(rows)


def main() -> int:
	parser = argparse.ArgumentParser(description="V3.4 Step 2 E2E benchmark vs PyTorch")
	parser.add_argument("--filter", default="", choices=["", *MODEL_SPECS], help="Only run the specified model name")
	parser.add_argument("--only-variant", type=str, default="", choices=[""] + VARIANTS)
	parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="Number of cyclic paired repeats")
	args = parser.parse_args()
	if args.repeats < 1:
		parser.error("--repeats must be positive")

	WORK_ROOT.mkdir(parents=True, exist_ok=True)
	RESULTS_DIR.mkdir(parents=True, exist_ok=True)
	stream = torch.cuda.Stream()

	is_full_run = not args.only_variant and not args.filter and args.repeats == DEFAULT_REPEATS
	summary_rows: List[Dict[str, object]] = []
	raw_rows: List[Dict[str, object]] = []

	for name, model, x, in_shape, warmup, iters, seed, w_sha, x_sha in build_models():
		if args.filter and name != args.filter:
			continue

		with torch.inference_mode():
			pt_ref = model(x).clone()
		if not torch.isfinite(pt_ref.float()).all():
			raise RuntimeError(f"[{name}] PyTorch reference produced non-finite values!")
		out_shape = tuple(pt_ref.shape)

		m_dir = WORK_ROOT / name
		mlir_path, raw_dir = export_fx_to_kw(model, x, m_dir / "fx_out")
		in_bin = m_dir / "x.bin"
		in_bin.write_bytes(x.cpu().view(torch.uint8).numpy().tobytes())

		# 集中编译 V2 配置基线 (none)、V3-linear (仅测压缩率分母) 与 V3-reuse 三份产物。
		pkg_v2 = compile_kw_pkg(mlir_path, raw_dir, m_dir / "pkg_v2_none", m_dir / "ir_v2_none", "none", False)
		pkg_v3_lin = compile_kw_pkg(mlir_path, raw_dir, m_dir / "pkg_v3_lin", m_dir / "ir_v3_lin", "linear", True)
		pkg_v3 = compile_kw_pkg(mlir_path, raw_dir, m_dir / "pkg_v3_reuse", m_dir / "ir_v3_reuse", "reuse", True)

		# 两级数值校验：1) KW-V3 vs KW-V2 逐字节 bit-exact；2) KW-V3 vs 原生 PyTorch FP16 allclose。
		out_v2_bin = m_dir / "out_v2.bin"
		out_v3_bin = m_dir / "out_v3.bin"
		run_kw_run(pathlib.Path(pkg_v2["pkg_dir"]), in_bin, out_v2_bin, False, 2, 5, 1)
		run_kw_run(pathlib.Path(pkg_v3["pkg_dir"]), in_bin, out_v3_bin, True, 2, 5, 1)

		v3_out = assert_bit_exact_bins(f"{name}/v3_vs_v2", out_v3_bin, out_v2_bin, out_shape)

		pt_ref_f32 = pt_ref.float().cpu()
		kw_vs_pt_err = float((v3_out - pt_ref_f32).abs().max().item())
		if not torch.allclose(v3_out, pt_ref_f32, atol=5e-3, rtol=2e-3):
			raise RuntimeError(f"[{name}] KW-V3 vs PyTorch mismatch: max_abs_err={kw_vs_pt_err:.3e}")

		# 单独运行单个变体时直接返回，不写入/覆盖正式 CSV。
		if args.only_variant:
			torch.cuda.synchronize()
			v = args.only_variant
			if v == "kw_v2_eager":
				st = run_kw_run(pathlib.Path(pkg_v2["pkg_dir"]), in_bin, None, False, warmup, iters, INNER_ROUNDS)
			elif v == "kw_v3_graph":
				st = run_kw_run(pathlib.Path(pkg_v3["pkg_dir"]), in_bin, None, True, warmup, iters, INNER_ROUNDS)
			elif v == "pytorch_eager":
				st = measure_pytorch_eager(model, x, stream, warmup, iters)
			else:
				st = measure_pytorch_graph(model, x, stream, pt_ref, warmup, iters)
			print(
				f"[SINGLE] {name} | {v} | median={st['median_us']:.2f} us ({st['min_us']:.2f}..{st['max_us']:.2f}) | "
				f"w_sha={w_sha[:12]} x_sha={x_sha[:12]}"
			)
			continue

		samples: Dict[str, List[float]] = {v: [] for v in VARIANTS}
		for rep in range(args.repeats):
			order = VARIANTS[rep % len(VARIANTS):] + VARIANTS[:rep % len(VARIANTS)]
			for pos, v in enumerate(order):
				torch.cuda.synchronize()
				if v == "kw_v2_eager":
					st = run_kw_run(pathlib.Path(pkg_v2["pkg_dir"]), in_bin, None, False, warmup, iters, INNER_ROUNDS)
				elif v == "kw_v3_graph":
					st = run_kw_run(pathlib.Path(pkg_v3["pkg_dir"]), in_bin, None, True, warmup, iters, INNER_ROUNDS)
				elif v == "pytorch_eager":
					st = measure_pytorch_eager(model, x, stream, warmup, iters)
				else:
					st = measure_pytorch_graph(model, x, stream, pt_ref, warmup, iters)
				samples[v].append(st["median_us"])
				raw_rows.append({
					"model": name,
					"variant": v,
					"repeat": rep,
					"position": pos,
					"warmup": warmup,
					"iters": iters,
					"inner_rounds": INNER_ROUNDS,
					"median_us": st["median_us"],
					"min_us": st["min_us"],
					"max_us": st["max_us"],
				})

		ws_lin = int(pkg_v3_lin["workspace_bytes"])
		ws_reuse = int(pkg_v3["workspace_bytes"])
		ws_saved_pct = ((1.0 - ws_reuse / ws_lin) * 100.0) if ws_lin > 0 else 0.0

		med = {v: statistics.median(samples[v]) for v in VARIANTS}
		w_pt_e, l_pt_e, t_pt_e = count_paired_wlt(samples["kw_v3_graph"], samples["pytorch_eager"])
		w_pt_g, l_pt_g, t_pt_g = count_paired_wlt(samples["kw_v3_graph"], samples["pytorch_graph"])

		row: Dict[str, object] = {
			"model": name,
			"seed": seed,
			"weights_sha256": w_sha,
			"input_sha256": x_sha,
			"v2_ops": pkg_v2["num_rt_ops"],
			"v3_ops": pkg_v3["num_rt_ops"],
			"v2_dyn_allocs": pkg_v2["dynamic_allocs"],
			"v3_dyn_allocs": pkg_v3["dynamic_allocs"],
			"ws_linear_bytes": ws_lin,
			"ws_reuse_bytes": ws_reuse,
			"ws_saved_pct": ws_saved_pct,
			"kw_v2_eager_us": med["kw_v2_eager"],
			"kw_v2_min_us": min(samples["kw_v2_eager"]),
			"kw_v2_max_us": max(samples["kw_v2_eager"]),
			"kw_v3_graph_us": med["kw_v3_graph"],
			"kw_v3_min_us": min(samples["kw_v3_graph"]),
			"kw_v3_max_us": max(samples["kw_v3_graph"]),
			"pytorch_eager_us": med["pytorch_eager"],
			"pt_eager_min_us": min(samples["pytorch_eager"]),
			"pt_eager_max_us": max(samples["pytorch_eager"]),
			"pytorch_graph_us": med["pytorch_graph"],
			"pt_graph_min_us": min(samples["pytorch_graph"]),
			"pt_graph_max_us": max(samples["pytorch_graph"]),
			"v3_vs_v2_speedup": med["kw_v2_eager"] / med["kw_v3_graph"],
			"v3_vs_pt_eager_speedup": med["pytorch_eager"] / med["kw_v3_graph"],
			"v3_vs_pt_graph_speedup": med["pytorch_graph"] / med["kw_v3_graph"],
			"v3_vs_pt_e_wins": w_pt_e,
			"v3_vs_pt_e_losses": l_pt_e,
			"v3_vs_pt_e_ties": t_pt_e,
			"v3_vs_pt_g_wins": w_pt_g,
			"v3_vs_pt_g_losses": l_pt_g,
			"v3_vs_pt_g_ties": t_pt_g,
			"v3_vs_v2_bit_exact": 1,
			"kw_vs_pt_max_err": kw_vs_pt_err,
		}
		summary_rows.append(row)
		print(
			f"[E2E] {name:<20s} | ops {row['v2_ops']}->{row['v3_ops']} | "
			f"dyn {row['v2_dyn_allocs']}->{row['v3_dyn_allocs']} | "
			f"ws {ws_lin}->{ws_reuse} B (-{ws_saved_pct:.2f}%) | "
			f"KW_V2={med['kw_v2_eager']:.2f} KW_V3={med['kw_v3_graph']:.2f} "
			f"PT_E={med['pytorch_eager']:.2f} PT_G={med['pytorch_graph']:.2f} us | "
			f"speedup vs V2={row['v3_vs_v2_speedup']:.2f}x vs PT_E={row['v3_vs_pt_eager_speedup']:.2f}x ({w_pt_e}/{l_pt_e}/{t_pt_e}) "
			f"vs PT_G={row['v3_vs_pt_graph_speedup']:.2f}x ({w_pt_g}/{l_pt_g}/{t_pt_g}) | "
			f"bit_exact=1 err={kw_vs_pt_err:.2e} | w={w_sha[:8]} x={x_sha[:8]}"
		)

	if is_full_run:
		if len(summary_rows) != len(MODEL_SPECS) or len(raw_rows) != len(MODEL_SPECS) * len(VARIANTS) * DEFAULT_REPEATS:
			raise RuntimeError("Incomplete E2E run, official CSVs not overwritten")
		write_csv(RESULTS_DIR / "v3_4_e2e_vs_pytorch_summary.csv", summary_rows)
		write_csv(RESULTS_DIR / "v3_4_e2e_vs_pytorch_raw.csv", raw_rows)
		print(f"\nSaved E2E benchmark CSVs under: {RESULTS_DIR} (repeats={args.repeats}, stable>={STABLE_MIN_WINS}/{args.repeats})")
	else:
		print(f"\n[INFO] Diagnostic run (filtered or repeats != {DEFAULT_REPEATS}): official CSVs not overwritten.")
	return 0


if __name__ == "__main__":
	sys.exit(main())

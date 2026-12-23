#!/usr/bin/env python3
"""KernelWeave V3.3 Round 2：三数据集划分、交替配对计时、Tie/稳定性与五指标选型脚本。"""

import csv
import hashlib
import pathlib
import re
import statistics
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import torch


KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
KW_OPT = KW_ROOT / "build" / "compiler" / "bin" / "kw-opt"
KWC_PY = KW_ROOT / "tools" / "kwc.py"
KW_RUN = KW_ROOT / "build" / "runtime" / "kw-run"
WORK_ROOT = KW_ROOT / "build" / "ablation_v3_3_round2"
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results" / "round2"

KW_RUN_RE = re.compile(
	r"plan=([a-z]+)\s+graph=(\d+)\s+ws=(\d+)\s+B\s+gpu_used_mib=([0-9.]+)\s+out_bytes=\d+\s+"
	r"avg_gpu=([0-9.]+)\s+ms\s+\([0-9.]+\s+us,\s+median=([0-9.]+)\s+ms,\s+"
	r"min=([0-9.]+)\s+ms,\s+max=([0-9.]+)\s+ms"
)
CAND_RE = re.compile(r'candidate\s*=\s*"([a-z0-9_]+)"')

WMMA_CANDIDATES = {
	"wmma_64_aligned",
	"wmma_64_general",
	"wmma_128_aligned",
	"wmma_128_general",
}

# 提前约定的工程平局容差与重复次数（属于工程判据，不作为统计显著性检验）。
REPEATS = 6
TIE_REL = 0.03
TIE_ABS_US = 0.3
STABLE_MIN_WINS = 5
NUM_TOL = 2e-3

# 1. 原始独立验证集（19 个，剔除历史反例 dec_m1_4096，保留 Round 1 原始随机种子 3301..3319）。
VAL_SHAPES: List[Tuple[str, str, int, int, int, int]] = [
	# (name, bucket, M, N, K, seed)
	("dec_m4_1025x1024", "narrow_decode", 4, 1025, 1024, 3301),
	("dec_m8_1025x1024", "narrow_decode", 8, 1025, 1024, 3302),
	("dec_m16_513x1024", "narrow_decode", 16, 513, 1024, 3303),
	("dec_m1_513x1024", "narrow_decode", 1, 513, 1024, 3304),
	("dec_m4_259x1024", "narrow_decode", 4, 259, 1024, 3305),

	("odd_37x257x131", "double_odd_boundary", 37, 257, 131, 3306),
	("odd_37x259x137", "double_odd_boundary", 37, 259, 137, 3307),
	("odd_32x257x131", "double_odd_boundary", 32, 257, 131, 3308),
	("odd_16x513x137", "double_odd_boundary", 16, 513, 137, 3309),
	("odd_37x513x131", "double_odd_boundary", 37, 513, 131, 3310),
	("odd_64x259x137", "double_odd_boundary", 64, 259, 137, 3311),
	("odd_128x257x131", "double_odd_boundary", 128, 257, 131, 3312),
	("odd_128x513x137", "double_odd_boundary", 128, 513, 137, 3313),

	("n1025_16x1025x256", "non_div_large_n", 16, 1025, 256, 3314),
	("n1025_37x1025x137", "non_div_large_n", 37, 1025, 137, 3315),
	("n1025_64x1025x256", "non_div_large_n", 64, 1025, 256, 3316),
	("n1025_128x1025x131", "non_div_large_n", 128, 1025, 131, 3317),

	("aln_32x256x128", "aligned_ref", 32, 256, 128, 3318),
	("aln_64x512x128", "aligned_ref", 64, 512, 128, 3319),
]

# 2. 本轮针对阈值下方与固定 MNK 对照补充的诊断样本（8 个，单独标记 dataset=diagnostic）。
EXTRA_SHAPES: List[Tuple[str, str, int, int, int, int]] = [
	("small_4x256x128", "small_work", 4, 256, 128, 3320),
	("small_8x256x128", "small_work", 8, 256, 128, 3321),
	("small_16x256x128", "small_work", 16, 256, 128, 3322),
	("small_8x512x128", "small_work", 8, 512, 128, 3323),

	("edge_37x256x128", "threshold", 37, 256, 128, 3324),
	("edge_64x256x128", "threshold", 64, 256, 128, 3325),

	("util_16x1024x128", "util_control", 16, 1024, 128, 3326),
	("util_4x4096x128", "util_control", 4, 4096, 128, 3327),
]

# 3. 历史反例与回归保护集（3 个，dec_m1_4096 沿用 Round 1 原始种子 3300）。
REGRESSION_SHAPES: List[Tuple[str, str, int, int, int, int]] = [
	("dec_m1_4096", "historical", 1, 4096, 4096, 3300),
	("mlp_odd_l1", "historical", 37, 259, 131, 3330),
	("tiny_64", "historical", 64, 64, 64, 3331),
]

ALL_SHAPES: List[Tuple[str, str, str, int, int, int, int]] = (
	[("validation", *s) for s in VAL_SHAPES]
	+ [("diagnostic", *s) for s in EXTRA_SHAPES]
	+ [("regression", *s) for s in REGRESSION_SHAPES]
)

POLICIES: List[Tuple[str, str, Optional[float]]] = [
	("work", "work", None),
	("linear-util", "linear-util", None),
	("power-util(0.25)", "power-util", 0.25),
	("power-util(0.50)", "power-util", 0.50),
	("power-util(0.75)", "power-util", 0.75),
]

OFFLINE_BASELINES = ["always-tiled", "always-wmma"]
EVAL_POLICY_LABELS = OFFLINE_BASELINES + [label for label, _, _ in POLICIES]


def run_cmd(cmd: List[str]) -> str:
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
			f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)
	return proc.stdout


def save_tensor_bin(tensor: torch.Tensor, path: pathlib.Path) -> None:
	raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
	path.write_bytes(raw)


def load_f32_bin(path: pathlib.Path, m: int, n: int) -> torch.Tensor:
	raw = path.read_bytes()
	expected_bytes = m * n * 4
	if len(raw) != expected_bytes:
		raise RuntimeError(f"Output byte size mismatch for {path}: got {len(raw)}, expected {expected_bytes}")
	t = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(m, n)
	if not torch.isfinite(t).all():
		raise RuntimeError(f"Non-finite values detected in {path}")
	return t


def file_hash(path: pathlib.Path) -> str:
	return hashlib.sha256(path.read_bytes()).hexdigest()


def single_gemm_mlir(m: int, n: int, k: int, layout: str) -> str:
	if layout == "NK":
		w_ty = f"tensor<{n}x{k}xf16>"
		attrs = '{layout = "NK", source = "w", transform = "none"}'
		mm_attr = "{transpose_b = true}"
	else:
		w_ty = f"tensor<{k}x{n}xf16>"
		attrs = '{layout = "KN", source = "w", transform = "none"}'
		mm_attr = "{transpose_b = false}"
	return (
		"module {\n"
		f"\tkw.weight @w : {w_ty} {attrs}\n"
		f"\tfunc.func @forward(%x: tensor<{m}x{k}xf16>) -> tensor<{m}x{n}xf32> {{\n"
		f"\t\t%w = kw.get_weight @w : {w_ty}\n"
		f"\t\t%y = kw.matmul %x, %w {mm_attr} : (tensor<{m}x{k}xf16>, {w_ty}) -> tensor<{m}x{n}xf32>\n"
		f"\t\treturn %y : tensor<{m}x{n}xf32>\n"
		"\t}\n"
		"}\n"
	)


def candidate_to_path(cand: str) -> str:
	if cand == "tiled":
		return "tiled"
	if cand in WMMA_CANDIDATES:
		return "wmma"
	raise RuntimeError(f"Unexpected GEMM candidate: '{cand}'")


def query_policy_candidate(m: int, n: int, k: int, policy: str, alpha: Optional[float]) -> str:
	# 直接调用真实 C++ kw-opt 获取策略决策，避免 Python 重复实现公式造成偏差。
	mlir_path = WORK_ROOT / "tmp_query.mlir"
	mlir_path.write_text(single_gemm_mlir(m, n, k, "NK"), encoding="utf-8")
	opts = [f"gemm-policy={policy}"]
	if alpha is not None:
		opts.append(f"gemm-util-alpha={alpha}")
	opt_str = " ".join(opts)
	out = run_cmd([
		str(KW_OPT), str(mlir_path),
		"--kw-verify-graph",
		f"--kw-prepack-weights={opt_str}",
		"--canonicalize", "--symbol-dce",
		f"--kw-dispatch-gemm={opt_str}",
	])
	cands = CAND_RE.findall(out)
	if len(cands) != 1:
		raise RuntimeError(f"Expected exactly 1 candidate from kw-opt, got {cands}:\n{out}")
	candidate_to_path(cands[0])
	return cands[0]


def compute_tile_util(m: int, n: int, k: int) -> float:
	use_small = (m < 1024 or n < 1024)
	bm = 64 if use_small else 128
	bn = 64 if use_small else 128
	bk = 32
	pm = ((m + bm - 1) // bm) * bm
	pn = ((n + bn - 1) // bn) * bn
	pk = ((k + bk - 1) // bk) * bk
	return float(m * n * k) / float(pm * pn * pk)


def compile_gemm(
	shape_dir: pathlib.Path,
	raw_dir: pathlib.Path,
	m: int,
	n: int,
	k: int,
	layout: str,
) -> Dict[str, object]:
	tag = "tiled" if layout == "NK" else "wmma"
	mlir_path = shape_dir / f"{tag}.mlir"
	pkg_dir = shape_dir / f"pkg_{tag}"
	ir_dir = shape_dir / f"ir_{tag}"
	out_bin = shape_dir / f"out_{tag}.bin"
	mlir_path.write_text(single_gemm_mlir(m, n, k, layout), encoding="utf-8")

	cmd = [
		"/bin/bash", str(KW_ROOT / "scripts" / "01_env.sh"),
		"python3", str(KWC_PY), str(mlir_path),
		"--weights-dir", str(raw_dir),
		"--out-dir", str(pkg_dir),
		"--dump-ir-dir", str(ir_dir),
		"--no-prepack",
		"--plan-memory-mode=reuse",
	]
	if layout == "KN":
		# 强制把 KN 分支送入 WMMA，测出真实的 WMMA 耗时。
		cmd.append("--min-wmma-work=1")
	run_cmd(cmd)

	kw_ir = (ir_dir / f"{tag}.kw.mlir").read_text(encoding="utf-8")
	cands = CAND_RE.findall(kw_ir)
	if len(cands) != 1:
		raise RuntimeError(f"Expected 1 candidate in {ir_dir / f'{tag}.kw.mlir'}, got {cands}")
	cand_name = cands[0]
	if layout == "NK" and cand_name != "tiled":
		raise RuntimeError(f"Expected 'tiled' for NK layout, got '{cand_name}'")
	if layout == "KN" and cand_name not in WMMA_CANDIDATES:
		raise RuntimeError(f"Expected WMMA candidate for KN layout, got '{cand_name}'")

	return {
		"pkg_dir": pkg_dir,
		"input_bin": raw_dir / "x.bin",
		"output_bin": out_bin,
		"candidate": cand_name,
	}


def bench_package(
	pkg: Dict[str, object],
	warmup: int,
	iters: int,
	rounds: int,
	save_output: bool = False,
) -> Dict[str, float]:
	cmd = [
		str(KW_RUN),
		"--model-dir", str(pkg["pkg_dir"]),
		"--input", str(pkg["input_bin"]),
		"--warmup", str(warmup),
		"--iters", str(iters),
		"--rounds", str(rounds),
		"--cuda-graph",
	]
	if save_output:
		cmd.extend(["--output", str(pkg["output_bin"])])
	run_out = run_cmd(cmd)
	stat = KW_RUN_RE.search(run_out)
	if not stat:
		raise RuntimeError(f"Failed to parse kw-run output:\n{run_out}")
	return {
		"avg_us": float(stat.group(5)) * 1000.0,
		"median_us": float(stat.group(6)) * 1000.0,
		"min_us": float(stat.group(7)) * 1000.0,
		"max_us": float(stat.group(8)) * 1000.0,
	}


def classify_oracle(tiled_us: float, wmma_us: float) -> str:
	best_us = min(tiled_us, wmma_us)
	tolerance = max(TIE_ABS_US, best_us * TIE_REL)
	if abs(tiled_us - wmma_us) <= tolerance:
		return "tie"
	return "wmma" if wmma_us < tiled_us else "tiled"


def bench_shapes() -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, Dict[str, str]]]:
	shape_rows: List[Dict[str, object]] = []
	raw_rows: List[Dict[str, object]] = []
	policy_decisions: Dict[str, Dict[str, str]] = {label: {} for label in EVAL_POLICY_LABELS}

	for idx, (dataset, name, bucket, m, n, k, seed) in enumerate(ALL_SHAPES):
		s_dir = WORK_ROOT / "shapes" / name
		raw_tiled = s_dir / "raw_nk"
		raw_wmma = s_dir / "raw_kn"
		raw_tiled.mkdir(parents=True, exist_ok=True)
		raw_wmma.mkdir(parents=True, exist_ok=True)

		torch.manual_seed(seed)
		x = (torch.randn(m, k, dtype=torch.float16) * 0.25).contiguous()
		w_nk = (torch.randn(n, k, dtype=torch.float16) * 0.25).contiguous()
		w_kn = w_nk.t().contiguous()
		save_tensor_bin(x, raw_tiled / "x.bin")
		save_tensor_bin(w_nk, raw_tiled / "w.bin")
		save_tensor_bin(x, raw_wmma / "x.bin")
		save_tensor_bin(w_kn, raw_wmma / "w.bin")

		work = m * n * k
		if work >= 64 * 1024 * 1024:
			warmup, iters, rounds = 10, 40, 7
		elif work >= 8 * 1024 * 1024:
			warmup, iters, rounds = 30, 120, 7
		else:
			warmup, iters, rounds = 50, 200, 7

		# 先完成两个模型包编译，避免把编译开销穿插在两次计时之间。
		packages = {
			"tiled": compile_gemm(s_dir, raw_tiled, m, n, k, "NK"),
			"wmma": compile_gemm(s_dir, raw_wmma, m, n, k, "KN"),
		}

		# 正式采样前各做一次不计入统计的预热并落盘验证数值正确性。
		bench_package(packages["tiled"], 2, 5, 1, save_output=True)
		bench_package(packages["wmma"], 2, 5, 1, save_output=True)

		t_res = load_f32_bin(pathlib.Path(packages["tiled"]["output_bin"]), m, n)
		w_res = load_f32_bin(pathlib.Path(packages["wmma"]["output_bin"]), m, n)
		ref = x.float() @ w_nk.float().T
		tiled_vs_wmma_err = float((t_res - w_res).abs().max().item())
		tiled_ref_err = float((t_res - ref).abs().max().item())
		wmma_ref_err = float((w_res - ref).abs().max().item())
		if max(tiled_vs_wmma_err, tiled_ref_err, wmma_ref_err) > NUM_TOL:
			raise RuntimeError(
				f"[{name}] numerical mismatch: tiled_vs_wmma={tiled_vs_wmma_err:.3e}, "
				f"tiled_ref={tiled_ref_err:.3e}, wmma_ref={wmma_ref_err:.3e}"
			)

		# 6 组交替配对测量：消除先后顺序与跨进程频点漂移的系统性偏差。
		samples: Dict[str, List[float]] = {"tiled": [], "wmma": []}
		pair_wmma_wins = 0
		pair_tiled_wins = 0
		pair_ties = 0
		for repeat in range(REPEATS):
			order = ["tiled", "wmma"] if repeat % 2 == 0 else ["wmma", "tiled"]
			pair_med: Dict[str, float] = {}
			for position, tag in enumerate(order):
				stat = bench_package(packages[tag], warmup, iters, rounds, save_output=False)
				samples[tag].append(stat["median_us"])
				pair_med[tag] = stat["median_us"]
				raw_rows.append({
					"dataset": dataset,
					"name": name,
					"M": m,
					"N": n,
					"K": k,
					"path": tag,
					"repeat": repeat,
					"position": position,
					"candidate": packages[tag]["candidate"],
					"warmup": warmup,
					"iters": iters,
					"rounds": rounds,
					"median_us": stat["median_us"],
					"min_us": stat["min_us"],
					"max_us": stat["max_us"],
				})
			pair_res = classify_oracle(pair_med["tiled"], pair_med["wmma"])
			if pair_res == "wmma":
				pair_wmma_wins += 1
			elif pair_res == "tiled":
				pair_tiled_wins += 1
			else:
				pair_ties += 1

		tiled_us = statistics.median(samples["tiled"])
		wmma_us = statistics.median(samples["wmma"])
		strict_oracle = "wmma" if wmma_us < tiled_us else "tiled"
		margin_oracle = classify_oracle(tiled_us, wmma_us)
		if margin_oracle == "tie":
			stable_oracle = "tie"
		elif margin_oracle == "wmma" and pair_wmma_wins >= STABLE_MIN_WINS:
			stable_oracle = "wmma"
		elif margin_oracle == "tiled" and pair_tiled_wins >= STABLE_MIN_WINS:
			stable_oracle = "tiled"
		else:
			stable_oracle = "unstable"

		tile_util = compute_tile_util(m, n, k)
		row: Dict[str, object] = {
			"dataset": dataset,
			"name": name,
			"bucket": bucket,
			"M": m,
			"N": n,
			"K": k,
			"mnk_m": work / 1e6,
			"tile_util": tile_util,
			"tiled_cand": packages["tiled"]["candidate"],
			"wmma_cand": packages["wmma"]["candidate"],
			"tiled_us": tiled_us,
			"wmma_us": wmma_us,
			"tiled_range_us": f"{min(samples['tiled']):.1f}..{max(samples['tiled']):.1f}",
			"wmma_range_us": f"{min(samples['wmma']):.1f}..{max(samples['wmma']):.1f}",
			"wmma_speedup": tiled_us / wmma_us,
			"strict_oracle": strict_oracle,
			"stable_oracle": stable_oracle,
			"wmma_wins": pair_wmma_wins,
			"tiled_wins": pair_tiled_wins,
			"tie_count": pair_ties,
			"tiled_vs_wmma_err": tiled_vs_wmma_err,
			"tiled_ref_err": tiled_ref_err,
			"wmma_ref_err": wmma_ref_err,
		}

		policy_decisions["always-tiled"][name] = "tiled"
		policy_decisions["always-wmma"][name] = "wmma"
		row["pick_always-tiled"] = "tiled"
		row["pick_always-wmma"] = "wmma"
		for label, pol, alpha in POLICIES:
			cand = query_policy_candidate(m, n, k, pol, alpha)
			pick = candidate_to_path(cand)
			policy_decisions[label][name] = pick
			row[f"pick_{label}"] = pick

		shape_rows.append(row)
		print(
			f"[{idx + 1:02d}/{len(ALL_SHAPES)}] [{dataset:<10s}] {name:<20s} "
			f"({m:>3}x{n:<4}x{k:<4}) util={tile_util:.3f} tiled={tiled_us:>6.2f}us "
			f"wmma={wmma_us:>6.2f}us ({tiled_us / wmma_us:.2f}x) "
			f"strict={strict_oracle:<5s} stable={stable_oracle:<8s} (W/T/E={pair_wmma_wins}/{pair_tiled_wins}/{pair_ties})"
		)

	return shape_rows, raw_rows, policy_decisions


def summarize_dataset(
	scope_name: str,
	rows: Sequence[Dict[str, object]],
	policy_decisions: Dict[str, Dict[str, str]],
) -> List[Dict[str, object]]:
	summary_rows: List[Dict[str, object]] = []
	n_total = len(rows)
	tie_count = sum(1 for r in rows if r["stable_oracle"] == "tie")
	unstable_count = sum(1 for r in rows if r["stable_oracle"] == "unstable")
	stable_count = n_total - tie_count - unstable_count

	for label in EVAL_POLICY_LABELS:
		strict_correct = 0
		strict_fp = 0
		strict_fn = 0
		stable_correct = 0
		stable_fp = 0
		stable_fn = 0
		total_regret_us = 0.0
		total_oracle_us = 0.0
		sum_regret_pct = 0.0
		max_regret_us = 0.0
		max_regret_pct = 0.0
		worst_shape_us = "-"
		worst_shape_pct = "-"

		for r in rows:
			name = str(r["name"])
			tiled_us = float(r["tiled_us"])
			wmma_us = float(r["wmma_us"])
			strict_oracle = str(r["strict_oracle"])
			stable_oracle = str(r["stable_oracle"])
			oracle_us = min(tiled_us, wmma_us)
			pick = policy_decisions[label][name]
			chosen_us = wmma_us if pick == "wmma" else tiled_us

			if pick == strict_oracle:
				strict_correct += 1
			elif pick == "wmma" and strict_oracle == "tiled":
				strict_fp += 1
			else:
				strict_fn += 1

			if stable_oracle in ("wmma", "tiled"):
				if pick == stable_oracle:
					stable_correct += 1
				elif pick == "wmma" and stable_oracle == "tiled":
					stable_fp += 1
				else:
					stable_fn += 1

			regret_us = chosen_us - oracle_us
			regret_pct = (regret_us / oracle_us) * 100.0 if oracle_us > 0.0 else 0.0
			total_regret_us += regret_us
			total_oracle_us += oracle_us
			sum_regret_pct += regret_pct
			if regret_us > max_regret_us:
				max_regret_us = regret_us
				worst_shape_us = name
			if regret_pct > max_regret_pct:
				max_regret_pct = regret_pct
				worst_shape_pct = name

		stable_acc = (stable_correct / stable_count * 100.0) if stable_count > 0 else 0.0
		weighted_regret = (total_regret_us / total_oracle_us * 100.0) if total_oracle_us > 0.0 else 0.0
		summary_rows.append({
			"dataset": scope_name,
			"policy": label,
			"correct": f"{strict_correct}/{n_total}",
			"accuracy_pct": (strict_correct / n_total) * 100.0,
			"stable_correct": f"{stable_correct}/{stable_count}",
			"stable_accuracy_pct": stable_acc,
			"stable_count": stable_count,
			"tie_count": tie_count,
			"unstable_count": unstable_count,
			"fp_wmma_regression": strict_fp,
			"fn_wmma_missed": strict_fn,
			"stable_fp": stable_fp,
			"stable_fn": stable_fn,
			"total_regret_us": total_regret_us,
			"mean_regret_pct": sum_regret_pct / n_total,
			"weighted_regret_pct": weighted_regret,
			"max_regret_us": max_regret_us,
			"max_regret_pct": max_regret_pct,
			"worst_shape_us": worst_shape_us,
			"worst_shape_pct": worst_shape_pct,
		})
	return summary_rows


def bench_e2e_policies() -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
	models = [
		("mlp_small", KW_ROOT / "examples" / "04_mlp_2layer_fp16_nk.mlir", 128, 128, 256, 64, 2401),
		("mlp_512", None, 512, 512, 512, 512, 2421),
		("mlp_odd", KW_ROOT / "examples" / "06_mlp_2layer_odd_fp16_nk.mlir", 37, 131, 259, 67, 2411),
		("mlp_decode_m4", None, 4, 1024, 1025, 67, 2431),
	]
	e2e_summary: List[Dict[str, object]] = []
	e2e_raw: List[Dict[str, object]] = []
	labels = [label for label, _, _ in POLICIES]

	for name, mlir_opt, m, k, h, n, seed in models:
		m_dir = WORK_ROOT / "e2e" / name
		raw_dir = m_dir / "raw"
		raw_dir.mkdir(parents=True, exist_ok=True)

		torch.manual_seed(seed)
		x = (torch.randn(m, k, dtype=torch.float16) * 0.25).contiguous()
		w1 = (torch.randn(h, k, dtype=torch.float16) * 0.25).contiguous()
		b1 = (torch.randn(h, dtype=torch.float32) * 0.1).contiguous()
		w2 = (torch.randn(n, h, dtype=torch.float16) * 0.25).contiguous()
		b2 = (torch.randn(n, dtype=torch.float32) * 0.1).contiguous()
		save_tensor_bin(x, raw_dir / "x.bin")
		save_tensor_bin(w1, raw_dir / "w1.bin")
		save_tensor_bin(b1, raw_dir / "b1.bin")
		save_tensor_bin(w2, raw_dir / "w2.bin")
		save_tensor_bin(b2, raw_dir / "b2.bin")

		# 与真实 IR 精度语义对齐的 CPU 参考（含第 1 层后的 .half() 舍入）。
		h_ref = torch.relu(x.float() @ w1.float().T + b1).half()
		ref_y = h_ref.float() @ w2.float().T + b2

		if mlir_opt is None:
			mlir_path = m_dir / f"{name}.mlir"
			mlir_path.write_text(
				"module {\n"
				f'\tkw.weight @w1 : tensor<{h}x{k}xf16> {{layout = "NK", source = "w1", transform = "none"}}\n'
				f'\tkw.weight @b1 : tensor<{h}xf32> {{layout = "1D", source = "b1", transform = "none"}}\n'
				f'\tkw.weight @w2 : tensor<{n}x{h}xf16> {{layout = "NK", source = "w2", transform = "none"}}\n'
				f'\tkw.weight @b2 : tensor<{n}xf32> {{layout = "1D", source = "b2", transform = "none"}}\n'
				f"\tfunc.func @forward(%x: tensor<{m}x{k}xf16>) -> tensor<{m}x{n}xf32> {{\n"
				f"\t\t%w1 = kw.get_weight @w1 : tensor<{h}x{k}xf16>\n"
				f"\t\t%b1 = kw.get_weight @b1 : tensor<{h}xf32>\n"
				f"\t\t%h1 = kw.matmul %x, %w1 {{transpose_b = true}} : (tensor<{m}x{k}xf16>, tensor<{h}x{k}xf16>) -> tensor<{m}x{h}xf32>\n"
				f"\t\t%h2 = kw.bias_add %h1, %b1 : (tensor<{m}x{h}xf32>, tensor<{h}xf32>) -> tensor<{m}x{h}xf32>\n"
				f"\t\t%h3 = kw.relu %h2 : tensor<{m}x{h}xf32> -> tensor<{m}x{h}xf32>\n"
				f"\t\t%h3_f16 = kw.cast %h3 : tensor<{m}x{h}xf32> -> tensor<{m}x{h}xf16>\n"
				f"\t\t%w2 = kw.get_weight @w2 : tensor<{n}x{h}xf16>\n"
				f"\t\t%b2 = kw.get_weight @b2 : tensor<{n}xf32>\n"
				f"\t\t%y1 = kw.matmul %h3_f16, %w2 {{transpose_b = true}} : (tensor<{m}x{h}xf16>, tensor<{n}x{h}xf16>) -> tensor<{m}x{n}xf32>\n"
				f"\t\t%y2 = kw.bias_add %y1, %b2 : (tensor<{m}x{n}xf32>, tensor<{n}xf32>) -> tensor<{m}x{n}xf32>\n"
				f"\t\treturn %y2 : tensor<{m}x{n}xf32>\n"
				"\t}\n"
				"}\n",
				encoding="utf-8",
			)
		else:
			mlir_path = mlir_opt

		# 先集中编译 5 种策略包，并记录 SHA-256 哈希以识别完全相同的部署产物。
		packages: Dict[str, Dict[str, object]] = {}
		samples: Dict[str, List[float]] = {label: [] for label in labels}
		ref_errs: Dict[str, float] = {}
		for label, pol, alpha in POLICIES:
			safe_tag = label.replace("(", "_").replace(")", "").replace(".", "p")
			pkg_dir = m_dir / f"pkg_{safe_tag}"
			ir_dir = m_dir / f"ir_{safe_tag}"
			out_bin = m_dir / f"out_{safe_tag}.bin"
			cmd = [
				"/bin/bash", str(KW_ROOT / "scripts" / "01_env.sh"),
				"python3", str(KWC_PY), str(mlir_path),
				"--weights-dir", str(raw_dir),
				"--out-dir", str(pkg_dir),
				"--dump-ir-dir", str(ir_dir),
				"--prepack", "--fuse-bias-relu", "--plan-memory-mode=reuse",
				f"--gemm-policy={pol}",
			]
			if alpha is not None:
				cmd.append(f"--gemm-util-alpha={alpha}")
			run_cmd(cmd)

			kw_ir = (ir_dir / f"{mlir_path.stem}.kw.mlir").read_text(encoding="utf-8")
			cands = CAND_RE.findall(kw_ir)
			if len(cands) != 2:
				raise RuntimeError(f"[{name}/{label}] expected 2 GEMM candidates, got {cands}")
			for c in cands:
				candidate_to_path(c)

			pkg = {
				"pkg_dir": pkg_dir,
				"input_bin": raw_dir / "x.bin",
				"output_bin": out_bin,
				"candidates": ",".join(cands),
				"so_sha256": file_hash(pkg_dir / "model.so")[:16],
				"weights_sha256": file_hash(pkg_dir / "weights.bin")[:16],
				"manifest_sha256": file_hash(pkg_dir / "weights.json")[:16],
			}
			packages[label] = pkg

			# 预热 + 精度匹配参考对拍。
			bench_package(pkg, 2, 5, 1, save_output=True)
			got_y = load_f32_bin(out_bin, m, n)
			err = float((got_y - ref_y).abs().max().item())
			ref_errs[label] = err
			if err > NUM_TOL:
				raise RuntimeError(f"[{name}/{label}] E2E ref mismatch: max_abs_err={err:.3e} > {NUM_TOL:.1e}")

		# 5 轮循环轮换顺序测量，让每个策略在每个测量位置各出现一次。
		for repeat in range(len(labels)):
			order = labels[repeat:] + labels[:repeat]
			for position, label in enumerate(order):
				stat = bench_package(packages[label], 50, 200, 7, save_output=False)
				samples[label].append(stat["median_us"])
				e2e_raw.append({
					"model": name,
					"policy": label,
					"repeat": repeat,
					"position": position,
					"candidates": packages[label]["candidates"],
					"median_us": stat["median_us"],
					"min_us": stat["min_us"],
					"max_us": stat["max_us"],
				})

		for label in labels:
			pkg = packages[label]
			med = statistics.median(samples[label])
			e2e_summary.append({
				"model": name,
				"policy": label,
				"candidates": pkg["candidates"],
				"so_sha256": pkg["so_sha256"],
				"weights_sha256": pkg["weights_sha256"],
				"manifest_sha256": pkg["manifest_sha256"],
				"ref_max_abs_err": ref_errs[label],
				"median_us": med,
				"min_us": min(samples[label]),
				"max_us": max(samples[label]),
			})
			print(
				f"[E2E] {name:<14s} | {label:<16s} | {str(pkg['candidates']):<33s} | "
				f"med={med:>6.2f}us ({min(samples[label]):.1f}..{max(samples[label]):.1f}) "
				f"so={pkg['so_sha256']} err={ref_errs[label]:.2e}"
			)

	return e2e_summary, e2e_raw


def write_csv(path: pathlib.Path, rows: List[Dict[str, object]]) -> None:
	with path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		writer.writeheader()
		writer.writerows(rows)


def main() -> int:
	RESULTS_DIR.mkdir(parents=True, exist_ok=True)
	WORK_ROOT.mkdir(parents=True, exist_ok=True)

	print(f"=== [1/2] Benchmarking {len(ALL_SHAPES)} FP16 GEMM shapes (paired interleaved x{REPEATS}, CUDA Graph) ===")
	shape_rows, raw_rows, policy_decisions = bench_shapes()

	scopes = [
		("validation", [r for r in shape_rows if r["dataset"] == "validation"]),
		("diagnostic", [r for r in shape_rows if r["dataset"] == "diagnostic"]),
		("validation+diagnostic", [r for r in shape_rows if r["dataset"] in ("validation", "diagnostic")]),
		("regression", [r for r in shape_rows if r["dataset"] == "regression"]),
	]
	summary_rows: List[Dict[str, object]] = []
	for scope_name, subset in scopes:
		summary_rows.extend(summarize_dataset(scope_name, subset, policy_decisions))

	# 单层实验结束后立即落盘 CSV，避免后续 E2E 异常丢失单层数据。
	write_csv(RESULTS_DIR / "v3_3_gemm_val_shapes.csv", shape_rows)
	write_csv(RESULTS_DIR / "v3_3_gemm_raw_timings.csv", raw_rows)
	write_csv(RESULTS_DIR / "v3_3_gemm_policy_summary.csv", summary_rows)

	print("\n=== [2/2] Benchmarking 4 representative AOT models x 5 policies (cyclic rotation) ===")
	e2e_summary, e2e_raw = bench_e2e_policies()
	write_csv(RESULTS_DIR / "v3_3_e2e_policy_compare.csv", e2e_summary)
	write_csv(RESULTS_DIR / "v3_3_e2e_raw_timings.csv", e2e_raw)

	for scope_name, _ in scopes:
		print(f"\n### Summary: {scope_name}")
		print("| Policy | Strict | Stable | Tie/Unst | FP/FN | TotalReg (us) | MeanReg | WtdReg | MaxReg (us) / Worst |")
		print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
		for r in summary_rows:
			if r["dataset"] != scope_name:
				continue
			print(
				f"| `{r['policy']}` | {r['correct']} ({r['accuracy_pct']:.1f}%) | "
				f"{r['stable_correct']} ({r['stable_accuracy_pct']:.1f}%) | "
				f"{r['tie_count']}/{r['unstable_count']} | "
				f"{r['fp_wmma_regression']}/{r['fn_wmma_missed']} | "
				f"{r['total_regret_us']:.2f} | {r['mean_regret_pct']:.2f}% | "
				f"{r['weighted_regret_pct']:.2f}% | {r['max_regret_us']:.2f} ({r['worst_shape_us']}) |"
			)

	print("\n### E2E Summary (5-round cyclic median)")
	print("| Model | Policy | Candidates | so_sha256 | RefErr | Median (us) | Min..Max (us) |")
	print("| --- | --- | --- | --- | ---: | ---: | ---: |")
	for r in e2e_summary:
		print(
			f"| `{r['model']}` | `{r['policy']}` | `{r['candidates']}` | `{r['so_sha256']}` | "
			f"{r['ref_max_abs_err']:.2e} | {r['median_us']:.2f} | {r['min_us']:.2f}..{r['max_us']:.2f} |"
		)
	print(f"\nSaved Round 2 CSVs under: {RESULTS_DIR}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
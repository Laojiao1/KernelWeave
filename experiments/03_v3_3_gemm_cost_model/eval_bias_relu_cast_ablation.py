#!/usr/bin/env python3
"""KernelWeave V3.3 BiasReLU+Cast vs BiasReLUCast 单变量交替配对消融实验。"""

import csv
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT))

from frontend.export_fx import export_fx_to_kw  # noqa: E402


KW_RUN = KW_ROOT / "build" / "runtime" / "kw-run"
WORK_ROOT = KW_ROOT / "build" / "ablation_v3_3_brc"
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results" / "brc_ablation"

KW_RUN_RE = re.compile(
	r"plan=([a-z]+)\s+graph=(\d+)\s+ws=(\d+)\s+B\s+gpu_used_mib=([0-9.]+)\s+out_bytes=\d+\s+"
	r"avg_gpu=([0-9.]+)\s+ms\s+\([0-9.]+\s+us,\s+median=([0-9.]+)\s+ms,\s+"
	r"min=([0-9.]+)\s+ms,\s+max=([0-9.]+)\s+ms"
)
KW_RT_COMPUTE_RE = re.compile(
	r"\bkw_rt\.(gemm|bias_add|relu|cast|bias_relu|bias_relu_cast|silu|mul|add|silu_mul|softmax)\b"
)

REPEATS = 6
TIE_ABS_US = 0.3
TIE_REL = 0.03
REF_TOL = 2e-3


def run_cmd(cmd: List[str]) -> str:
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
	if proc.returncode != 0:
		raise RuntimeError(
			f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
			f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
		)
	return proc.stdout


def file_hash(path: pathlib.Path) -> str:
	return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_f32_bin(path: pathlib.Path, m: int, n: int) -> torch.Tensor:
	raw = path.read_bytes()
	expected = m * n * 4
	if len(raw) != expected:
		raise RuntimeError(f"Output size mismatch for {path}: got {len(raw)}, expected {expected}")
	t = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(m, n)
	if not torch.isfinite(t).all():
		raise RuntimeError(f"Non-finite values in {path}")
	return t


def compile_variant(
	mlir_path: pathlib.Path,
	raw_dir: pathlib.Path,
	pkg_dir: pathlib.Path,
	ir_dir: pathlib.Path,
	fuse_brc: bool,
) -> Dict[str, object]:
	# 单一控制变量：仅切换 --fuse-bias-relu-cast，其余 Pass 与默认 work 策略保持完全一致。
	cmd = [
		"/bin/bash", str(KW_ROOT / "scripts" / "01_env.sh"),
		"python3", str(KW_ROOT / "tools" / "kwc.py"), str(mlir_path),
		"--weights-dir", str(raw_dir),
		"--out-dir", str(pkg_dir),
		"--dump-ir-dir", str(ir_dir),
		"--prepack", "--fuse-bias-relu",
		"--fuse-bias-relu-cast" if fuse_brc else "--no-fuse-bias-relu-cast",
		"--plan-memory-mode=reuse",
		"--gemm-policy=work",
	]
	run_cmd(cmd)
	manifest = json.loads((pkg_dir / "weights.json").read_text(encoding="utf-8"))
	kw_rt_text = (ir_dir / f"{mlir_path.stem}.kw_rt.mlir").read_text(encoding="utf-8")
	ops = KW_RT_COMPUTE_RE.findall(kw_rt_text)
	return {
		"pkg_dir": pkg_dir,
		"workspace_bytes": int(manifest["workspace_bytes"]),
		"num_rt_ops": len(ops),
		"rt_ops": ",".join(ops),
		"so_sha256": file_hash(pkg_dir / "model.so"),
	}


def bench_graph(pkg_dir: pathlib.Path, input_bin: pathlib.Path, output_bin: pathlib.Path,
	warmup: int, iters: int, rounds: int, save_output: bool = False) -> Dict[str, float]:
	cmd = [
		str(KW_RUN),
		"--model-dir", str(pkg_dir),
		"--input", str(input_bin),
		"--warmup", str(warmup),
		"--iters", str(iters),
		"--rounds", str(rounds),
		"--cuda-graph",
	]
	if save_output:
		cmd.extend(["--output", str(output_bin)])
	out = run_cmd(cmd)
	stat = KW_RUN_RE.search(out)
	if not stat:
		raise RuntimeError(f"Failed to parse kw-run output:\n{out}")
	return {
		"median_us": float(stat.group(6)) * 1000.0,
		"min_us": float(stat.group(7)) * 1000.0,
		"max_us": float(stat.group(8)) * 1000.0,
	}


def write_csv(path: pathlib.Path, rows: List[Dict[str, object]]) -> None:
	with path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		writer.writeheader()
		writer.writerows(rows)


def run_ablation() -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
	# 覆盖 128 KiB、1 MiB、8 MiB 三档被消除的中间 FP32 激活体积，避免仅测短核受频点双峰掩盖。
	cases = [
		("mlp_small", 128, 128, 256, 64, 50, 200, 7, 3351),
		("mlp_512", 512, 512, 512, 512, 50, 200, 7, 3352),
		("mlp_2048", 2048, 1024, 1024, 512, 10, 40, 7, 3353),
	]
	summary_rows: List[Dict[str, object]] = []
	raw_rows: List[Dict[str, object]] = []

	for name, m, k, h, n, warmup, iters, rounds, seed in cases:
		torch.manual_seed(seed)
		model = nn.Sequential(
			nn.Linear(k, h),
			nn.ReLU(),
			nn.Linear(h, n),
		).half().eval()
		with torch.no_grad():
			for p in model.parameters():
				p.mul_(0.25)
		x = (torch.randn(m, k, dtype=torch.float16) * 0.25).contiguous()

		l1, l2 = model[0], model[2]
		ref = torch.relu(x.float() @ l1.weight.float().T + l1.bias.float()).half()
		ref = ref.float() @ l2.weight.float().T + l2.bias.float()

		c_dir = WORK_ROOT / name
		mlir_path, raw_dir = export_fx_to_kw(model, x, c_dir / "fx_out")
		in_bin = c_dir / "x.bin"
		in_bin.write_bytes(x.view(torch.uint8).numpy().tobytes())

		variants = {
			"br": compile_variant(mlir_path, raw_dir, c_dir / "pkg_br", c_dir / "ir_br", False),
			"brc": compile_variant(mlir_path, raw_dir, c_dir / "pkg_brc", c_dir / "ir_brc", True),
		}

		out_bins = {"br": c_dir / "out_br.bin", "brc": c_dir / "out_brc.bin"}
		# 采样前各做一次不计入统计的预热并验证逐位一致及参考误差。
		for tag in ("br", "brc"):
			bench_graph(pathlib.Path(variants[tag]["pkg_dir"]), in_bin, out_bins[tag], 2, 5, 1, save_output=True)

		res_br = load_f32_bin(out_bins["br"], m, n)
		res_brc = load_f32_bin(out_bins["brc"], m, n)
		brc_vs_br_err = float((res_brc - res_br).abs().max().item())
		brc_ref_err = float((res_brc - ref).abs().max().item())
		if brc_vs_br_err != 0.0 or brc_ref_err > REF_TOL:
			raise RuntimeError(
				f"[{name}] numerical mismatch: brc_vs_br={brc_vs_br_err:.3e}, brc_ref={brc_ref_err:.3e}"
			)

		# 6 组交替配对测量，消除先后顺序与跨进程频点漂移影响。
		samples: Dict[str, List[float]] = {"br": [], "brc": []}
		brc_wins = 0
		br_wins = 0
		ties = 0
		for repeat in range(REPEATS):
			order = ["br", "brc"] if repeat % 2 == 0 else ["brc", "br"]
			pair_med: Dict[str, float] = {}
			for pos, tag in enumerate(order):
				stat = bench_graph(
					pathlib.Path(variants[tag]["pkg_dir"]), in_bin, out_bins[tag],
					warmup, iters, rounds, save_output=False
				)
				samples[tag].append(stat["median_us"])
				pair_med[tag] = stat["median_us"]
				raw_rows.append({
					"model": name,
					"variant": tag,
					"repeat": repeat,
					"position": pos,
					"warmup": warmup,
					"iters": iters,
					"rounds": rounds,
					"median_us": stat["median_us"],
					"min_us": stat["min_us"],
					"max_us": stat["max_us"],
				})
			diff = pair_med["br"] - pair_med["brc"]
			tol = max(TIE_ABS_US, min(pair_med["br"], pair_med["brc"]) * TIE_REL)
			if abs(diff) <= tol:
				ties += 1
			elif diff > 0:
				brc_wins += 1
			else:
				br_wins += 1

		br_us = statistics.median(samples["br"])
		brc_us = statistics.median(samples["brc"])
		br_ws = int(variants["br"]["workspace_bytes"])
		brc_ws = int(variants["brc"]["workspace_bytes"])
		ws_saved_pct = (1.0 - brc_ws / br_ws) * 100.0
		delta_us = br_us - brc_us
		speedup = br_us / brc_us

		summary_rows.append({
			"model": name,
			"M": m,
			"K": k,
			"H": h,
			"N": n,
			"br_ops": variants["br"]["num_rt_ops"],
			"brc_ops": variants["brc"]["num_rt_ops"],
			"br_ws_bytes": br_ws,
			"brc_ws_bytes": brc_ws,
			"ws_saved_pct": ws_saved_pct,
			"br_so_sha256": variants["br"]["so_sha256"],
			"brc_so_sha256": variants["brc"]["so_sha256"],
			"brc_vs_br_err": brc_vs_br_err,
			"brc_ref_err": brc_ref_err,
			"br_median_us": br_us,
			"brc_median_us": brc_us,
			"delta_us": delta_us,
			"speedup": speedup,
			"br_range_us": f"{min(samples['br']):.1f}..{max(samples['br']):.1f}",
			"brc_range_us": f"{min(samples['brc']):.1f}..{max(samples['brc']):.1f}",
			"brc_wins": brc_wins,
			"br_wins": br_wins,
			"ties": ties,
		})
		print(
			f"[ABL] {name:<10s} | ops {variants['br']['num_rt_ops']}->{variants['brc']['num_rt_ops']} | "
			f"ws {br_ws}->{brc_ws} B (-{ws_saved_pct:.2f}%) | "
			f"br={br_us:.2f}us brc={brc_us:.2f}us (delta={delta_us:+.2f}us, {speedup:.3f}x, "
			f"W/L/T={brc_wins}/{br_wins}/{ties})"
		)

	return summary_rows, raw_rows


def main() -> int:
	WORK_ROOT.mkdir(parents=True, exist_ok=True)
	RESULTS_DIR.mkdir(parents=True, exist_ok=True)
	summary_rows, raw_rows = run_ablation()
	write_csv(RESULTS_DIR / "v3_3_brc_ablation_summary.csv", summary_rows)
	write_csv(RESULTS_DIR / "v3_3_brc_ablation_raw.csv", raw_rows)
	print(f"Saved BiasReLUCast ablation CSVs under: {RESULTS_DIR}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
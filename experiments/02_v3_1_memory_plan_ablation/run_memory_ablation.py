#!/usr/bin/env python3
"""KernelWeave V3.1 四组控制变量实验（D/E/F/G x 4 代表性模型，纯 Python 3.8 标准库）。"""

import array
import csv
import json
import math
import pathlib
import random
import re
import struct
import subprocess
import sys
from typing import Dict, List, Tuple


KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
KWC_PY = KW_ROOT / "tools" / "kwc.py"
KW_RUN = KW_ROOT / "build" / "runtime" / "kw-run"
V2_ABLATION_ROOT = KW_ROOT / "build" / "ablation"
WORK_ROOT = KW_ROOT / "build" / "ablation_v3_1"
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"

KW_RUN_RE = re.compile(
	r"plan=([a-z]+)\s+graph=(\d+)\s+ws=(\d+)\s+B\s+gpu_used_mib=([0-9.]+)\s+out_bytes=\d+\s+"
	r"avg_gpu=([0-9.]+)\s+ms\s+\([0-9.]+\s+us,\s+median=([0-9.]+)\s+ms,\s+"
	r"min=([0-9.]+)\s+ms,\s+max=([0-9.]+)\s+ms"
)

GROUPS = [
	("D", "none", False),
	("E", "linear", False),
	("F", "reuse", False),
	("G", "reuse", True),
]


def gen_mlp_fp16_mlir(m: int, k: int, h: int, n: int) -> str:
	return (
		"module {\n"
		f"\tkw.weight @w1 : tensor<{h}x{k}xf16> {{layout = \"NK\", source = \"w1\", transform = \"none\"}}\n"
		f"\tkw.weight @b1 : tensor<{h}xf32> {{layout = \"1D\", source = \"b1\", transform = \"none\"}}\n"
		f"\tkw.weight @w2 : tensor<{n}x{h}xf16> {{layout = \"NK\", source = \"w2\", transform = \"none\"}}\n"
		f"\tkw.weight @b2 : tensor<{n}xf32> {{layout = \"1D\", source = \"b2\", transform = \"none\"}}\n\n"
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
		"}\n"
	)


def gen_linear_relu_fp16_mlir(m: int, k: int, n: int) -> str:
	return (
		"module {\n"
		f"\tkw.weight @w1 : tensor<{n}x{k}xf16> {{layout = \"NK\", source = \"w1\", transform = \"none\"}}\n"
		f"\tkw.weight @b1 : tensor<{n}xf32> {{layout = \"1D\", source = \"b1\", transform = \"none\"}}\n\n"
		f"\tfunc.func @forward(%x: tensor<{m}x{k}xf16>) -> tensor<{m}x{n}xf32> {{\n"
		f"\t\t%w1 = kw.get_weight @w1 : tensor<{n}x{k}xf16>\n"
		f"\t\t%b1 = kw.get_weight @b1 : tensor<{n}xf32>\n"
		f"\t\t%h1 = kw.matmul %x, %w1 {{transpose_b = true}} : (tensor<{m}x{k}xf16>, tensor<{n}x{k}xf16>) -> tensor<{m}x{n}xf32>\n"
		f"\t\t%h2 = kw.bias_add %h1, %b1 : (tensor<{m}x{n}xf32>, tensor<{n}xf32>) -> tensor<{m}x{n}xf32>\n"
		f"\t\t%y = kw.relu %h2 : tensor<{m}x{n}xf32> -> tensor<{m}x{n}xf32>\n"
		f"\t\treturn %y : tensor<{m}x{n}xf32>\n"
		"\t}\n"
		"}\n"
	)


def make_f32_list(n: int, seed: int) -> List[float]:
	rng = random.Random(seed)
	return [rng.uniform(-0.25, 0.25) for _ in range(n)]


def ensure_raw_fp16_weights(model_name: str, spec: Dict[str, object]) -> pathlib.Path:
	# 优先复用 V2.4 已生成的同源 FP16 原始数据；若不存在则按相同种子就地生成。
	v2_raw = V2_ABLATION_ROOT / model_name / "weights_raw" / "fp16"
	if (v2_raw / "x.bin").is_file():
		return v2_raw

	raw_dir = WORK_ROOT / model_name / "weights_raw" / "fp16"
	raw_dir.mkdir(parents=True, exist_ok=True)
	if (raw_dir / "x.bin").is_file():
		return raw_dir

	seed = int(spec["seed"])
	m, k, n = int(spec["m"]), int(spec["k"]), int(spec["n"])
	(raw_dir / "x.bin").write_bytes(struct.pack(f"<{m * k}e", *make_f32_list(m * k, seed + 1)))
	if spec["kind"] == "mlp":
		h = int(spec["h"])
		(raw_dir / "w1.bin").write_bytes(struct.pack(f"<{h * k}e", *make_f32_list(h * k, seed + 2)))
		(raw_dir / "b1.bin").write_bytes(array.array("f", make_f32_list(h, seed + 3)).tobytes())
		(raw_dir / "w2.bin").write_bytes(struct.pack(f"<{n * h}e", *make_f32_list(n * h, seed + 4)))
		(raw_dir / "b2.bin").write_bytes(array.array("f", make_f32_list(n, seed + 5)).tobytes())
	else:
		(raw_dir / "w1.bin").write_bytes(struct.pack(f"<{n * k}e", *make_f32_list(n * k, seed + 2)))
		(raw_dir / "b1.bin").write_bytes(array.array("f", make_f32_list(n, seed + 3)).tobytes())
	return raw_dir


def ensure_fp16_mlir(model_name: str, spec: Dict[str, object]) -> pathlib.Path:
	if "fp16_mlir" in spec:
		return pathlib.Path(spec["fp16_mlir"])
	model_dir = WORK_ROOT / model_name / "models"
	model_dir.mkdir(parents=True, exist_ok=True)
	mlir_path = model_dir / f"{model_name}_fp16_nk.mlir"
	if spec["kind"] == "mlp":
		mlir_path.write_text(
			gen_mlp_fp16_mlir(int(spec["m"]), int(spec["k"]), int(spec["h"]), int(spec["n"])),
			encoding="utf-8",
		)
	else:
		mlir_path.write_text(
			gen_linear_relu_fp16_mlir(int(spec["m"]), int(spec["k"]), int(spec["n"])),
			encoding="utf-8",
		)
	return mlir_path


def compare_f32_bins(path_a: pathlib.Path, path_b: pathlib.Path) -> float:
	a = array.array("f")
	b = array.array("f")
	a.frombytes(path_a.read_bytes())
	b.frombytes(path_b.read_bytes())
	if len(a) != len(b):
		raise RuntimeError(f"Output element count mismatch: {len(a)} vs {len(b)}")
	max_abs = 0.0
	for idx, (va, vb) in enumerate(zip(a, b)):
		if not math.isfinite(va) or not math.isfinite(vb):
			raise RuntimeError(f"Non-finite output at idx={idx}: {va} vs {vb}")
		diff = abs(va - vb)
		if diff > max_abs:
			max_abs = diff
	return max_abs


def run_cmd(cmd: List[str]) -> str:
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
	if proc.returncode != 0:
		sys.stderr.write(f"[v3.1-ablation] Command failed: {' '.join(cmd)}\n")
		if proc.stdout:
			sys.stderr.write(proc.stdout + "\n")
		if proc.stderr:
			sys.stderr.write(proc.stderr + "\n")
		raise RuntimeError("Subprocess failed")
	return proc.stdout


def main() -> int:
	if not KW_RUN.is_file():
		sys.stderr.write(f"[v3.1-ablation] Missing {KW_RUN}. Run scripts/02_build_and_check.sh first.\n")
		return 1

	RESULTS_DIR.mkdir(parents=True, exist_ok=True)
	WORK_ROOT.mkdir(parents=True, exist_ok=True)

	models: List[Tuple[str, Dict[str, object]]] = [
		("mlp_small", {
			"kind": "mlp", "m": 128, "k": 128, "h": 256, "n": 64, "seed": 2401,
			"fp16_mlir": KW_ROOT / "examples" / "04_mlp_2layer_fp16_nk.mlir",
			"warmup": 50, "iters": 200, "rounds": 7,
		}),
		("mlp_odd", {
			"kind": "mlp", "m": 37, "k": 131, "h": 259, "n": 67, "seed": 2411,
			"fp16_mlir": KW_ROOT / "examples" / "06_mlp_2layer_odd_fp16_nk.mlir",
			"warmup": 50, "iters": 200, "rounds": 7,
		}),
		("mlp_512", {
			"kind": "mlp", "m": 512, "k": 512, "h": 512, "n": 512, "seed": 2421,
			"warmup": 50, "iters": 200, "rounds": 7,
		}),
		("linear_2048", {
			"kind": "linear_relu", "m": 2048, "k": 2048, "n": 2048, "seed": 2431,
			"warmup": 10, "iters": 30, "rounds": 5,
		}),
	]

	rows: List[Dict[str, object]] = []

	for model_name, spec in models:
		print(f"\n=== V3.1 Memory Plan & CUDA Graph Ablation: {model_name} ===")
		raw_dir = ensure_raw_fp16_weights(model_name, spec)
		mlir_path = ensure_fp16_mlir(model_name, spec)

		compiled_pkgs: Dict[str, pathlib.Path] = {}
		out_bins: Dict[str, pathlib.Path] = {}
		group_rows: Dict[str, Dict[str, object]] = {}

		for g_name, plan_mode, use_graph in GROUPS:
			if plan_mode not in compiled_pkgs:
				pkg_dir = WORK_ROOT / model_name / f"plan_{plan_mode}_pkg"
				ir_dir = WORK_ROOT / model_name / f"plan_{plan_mode}_ir"
				run_cmd([
					sys.executable, str(KWC_PY), str(mlir_path),
					"--weights-dir", str(raw_dir),
					"--out-dir", str(pkg_dir),
					"--dump-ir-dir", str(ir_dir),
					"--prepack",
					"--fuse-bias-relu",
					f"--plan-memory-mode={plan_mode}",
				])
				compiled_pkgs[plan_mode] = pkg_dir

			pkg_dir = compiled_pkgs[plan_mode]
			manifest = json.loads((pkg_dir / "weights.json").read_text(encoding="utf-8"))
			out_bin = WORK_ROOT / model_name / f"group_{g_name}_out.bin"
			cmd = [
				str(KW_RUN),
				"--model-dir", str(pkg_dir),
				"--input", str(raw_dir / "x.bin"),
				"--output", str(out_bin),
				"--warmup", str(spec["warmup"]),
				"--iters", str(spec["iters"]),
				"--rounds", str(spec["rounds"]),
			]
			if use_graph:
				cmd.append("--cuda-graph")
			run_out = run_cmd(cmd)
			m_stat = KW_RUN_RE.search(run_out)
			if not m_stat:
				raise RuntimeError(f"Failed to parse kw-run output: {run_out}")

			gpu_used_mib = float(m_stat.group(4))
			mean_ms = float(m_stat.group(5))
			median_ms = float(m_stat.group(6))
			min_ms = float(m_stat.group(7))
			max_ms = float(m_stat.group(8))

			row = {
				"model": model_name,
				"group": g_name,
				"plan_mode": plan_mode,
				"cuda_graph": int(use_graph),
				"workspace_bytes": int(manifest["workspace_bytes"]),
				"dynamic_allocs": int(manifest["dynamic_allocs"]),
				"ws_compression_pct": 0.0,
				"gpu_used_mib": gpu_used_mib,
				"warmup": spec["warmup"],
				"iters": spec["iters"],
				"rounds": spec["rounds"],
				"median_us": median_ms * 1000.0,
				"mean_us": mean_ms * 1000.0,
				"min_us": min_ms * 1000.0,
				"max_us": max_ms * 1000.0,
				"speedup_vs_D": 1.0,
				"speedup_vs_E": 0.0,
				"speedup_vs_F": 0.0,
				"max_abs_err_vs_D": 0.0,
			}
			group_rows[g_name] = row
			out_bins[g_name] = out_bin
			print(
				f"  [{model_name} | {g_name}] mode={plan_mode:<6s} graph={int(use_graph)} "
				f"ws={row['workspace_bytes']:>9d} B dyn={row['dynamic_allocs']} "
				f"median={row['median_us']:.1f} us (min={row['min_us']:.1f}, max={row['max_us']:.1f}) "
				f"gpu_used={gpu_used_mib:.1f} MiB"
			)

		# 数值硬校验：E/F/G 仅改变显存管理与提交方式，必须与 D 组逐字节一致。
		for g_name in ("E", "F", "G"):
			err = compare_f32_bins(out_bins["D"], out_bins[g_name])
			if err != 0.0:
				raise RuntimeError(f"[{model_name}] Group {g_name} vs D mismatch: max_abs_err={err}")
			group_rows[g_name]["max_abs_err_vs_D"] = err

		ws_e = int(group_rows["E"]["workspace_bytes"])
		med_d = float(group_rows["D"]["median_us"])
		med_e = float(group_rows["E"]["median_us"])
		med_f = float(group_rows["F"]["median_us"])

		for g_name in ("D", "E", "F", "G"):
			row = group_rows[g_name]
			med = float(row["median_us"])
			if ws_e > 0 and g_name in ("F", "G"):
				row["ws_compression_pct"] = (1.0 - float(row["workspace_bytes"]) / float(ws_e)) * 100.0
			row["speedup_vs_D"] = med_d / med
			row["speedup_vs_E"] = med_e / med if g_name in ("E", "F", "G") else 0.0
			row["speedup_vs_F"] = med_f / med if g_name in ("F", "G") else 0.0
			rows.append(row)

	csv_path = RESULTS_DIR / "v3_1_memory_plan_ablation.csv"
	with csv_path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		writer.writeheader()
		for r in rows:
			writer.writerow(r)

	print(f"\nSaved V3.1 ablation CSV to: {csv_path}\n")
	print("| Model | Group | Plan | Graph | Workspace (B) | Compress | DynAllocs | Median (us) | GPU Used (MiB) | vs D | E->F | F->G |")
	print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
	for r in rows:
		comp = f"{r['ws_compression_pct']:.2f}%" if r["group"] in ("F", "G") else "-"
		sp_ef = f"{r['speedup_vs_E']:.2f}x" if r["group"] == "F" else "-"
		sp_fg = f"{r['speedup_vs_F']:.2f}x" if r["group"] == "G" else "-"
		print(
			f"| `{r['model']}` | {r['group']} | `{r['plan_mode']}` | {r['cuda_graph']} | "
			f"{r['workspace_bytes']} | {comp} | {r['dynamic_allocs']} | "
			f"{r['median_us']:.1f} | {r['gpu_used_mib']:.1f} | {r['speedup_vs_D']:.2f}x | {sp_ef} | {sp_fg} |"
		)
	return 0


if __name__ == "__main__":
	sys.exit(main())
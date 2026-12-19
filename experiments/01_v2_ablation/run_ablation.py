#!/usr/bin/env python3
"""KernelWeave V2.4 四组控制变量消融脚本（A/B/C/D x 4 代表性模型，纯 Python 3.8 标准库）。"""

import array
import csv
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
WORK_ROOT = KW_ROOT / "build" / "ablation"
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"

# 解析 kw-run 扩展后的单行稳态延迟汇总。
KW_RUN_RE = re.compile(
	r"avg_gpu=([0-9.]+)\s+ms\s+\([0-9.]+\s+us,\s+median=([0-9.]+)\s+ms,\s+"
	r"min=([0-9.]+)\s+ms,\s+max=([0-9.]+)\s+ms"
)

GROUPS = [
	("A", "fp32", False, False),
	("B", "fp16", False, False),
	("C", "fp16", True, False),
	("D", "fp16", True, True),
]


def gen_mlp_mlir(dtype: str, m: int, k: int, h: int, n: int) -> str:
	"""生成两层 MLP 静态图：FP32 全精度或 FP16 显式 Cast 精度语义。"""
	if dtype == "fp32":
		return (
			"module {\n"
			f"\tkw.weight @w1 : tensor<{h}x{k}xf32> {{layout = \"NK\", source = \"w1\", transform = \"none\"}}\n"
			f"\tkw.weight @b1 : tensor<{h}xf32> {{layout = \"1D\", source = \"b1\", transform = \"none\"}}\n"
			f"\tkw.weight @w2 : tensor<{n}x{h}xf32> {{layout = \"NK\", source = \"w2\", transform = \"none\"}}\n"
			f"\tkw.weight @b2 : tensor<{n}xf32> {{layout = \"1D\", source = \"b2\", transform = \"none\"}}\n\n"
			f"\tfunc.func @forward(%x: tensor<{m}x{k}xf32>) -> tensor<{m}x{n}xf32> {{\n"
			f"\t\t%w1 = kw.get_weight @w1 : tensor<{h}x{k}xf32>\n"
			f"\t\t%b1 = kw.get_weight @b1 : tensor<{h}xf32>\n"
			f"\t\t%h1 = kw.matmul %x, %w1 {{transpose_b = true}} : (tensor<{m}x{k}xf32>, tensor<{h}x{k}xf32>) -> tensor<{m}x{h}xf32>\n"
			f"\t\t%h2 = kw.bias_add %h1, %b1 : (tensor<{m}x{h}xf32>, tensor<{h}xf32>) -> tensor<{m}x{h}xf32>\n"
			f"\t\t%h3 = kw.relu %h2 : tensor<{m}x{h}xf32> -> tensor<{m}x{h}xf32>\n"
			f"\t\t%w2 = kw.get_weight @w2 : tensor<{n}x{h}xf32>\n"
			f"\t\t%b2 = kw.get_weight @b2 : tensor<{n}xf32>\n"
			f"\t\t%y1 = kw.matmul %h3, %w2 {{transpose_b = true}} : (tensor<{m}x{h}xf32>, tensor<{n}x{h}xf32>) -> tensor<{m}x{n}xf32>\n"
			f"\t\t%y2 = kw.bias_add %y1, %b2 : (tensor<{m}x{n}xf32>, tensor<{n}xf32>) -> tensor<{m}x{n}xf32>\n"
			f"\t\treturn %y2 : tensor<{m}x{n}xf32>\n"
			"\t}\n"
			"}\n"
		)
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


def gen_linear_relu_mlir(dtype: str, m: int, k: int, n: int) -> str:
	"""生成单层 Linear + BiasAdd + ReLU 静态图，用于大矩阵 wmma_128_aligned 与末层 16 MiB 融合测试。"""
	in_ty = "f32" if dtype == "fp32" else "f16"
	return (
		"module {\n"
		f"\tkw.weight @w1 : tensor<{n}x{k}x{in_ty}> {{layout = \"NK\", source = \"w1\", transform = \"none\"}}\n"
		f"\tkw.weight @b1 : tensor<{n}xf32> {{layout = \"1D\", source = \"b1\", transform = \"none\"}}\n\n"
		f"\tfunc.func @forward(%x: tensor<{m}x{k}x{in_ty}>) -> tensor<{m}x{n}xf32> {{\n"
		f"\t\t%w1 = kw.get_weight @w1 : tensor<{n}x{k}x{in_ty}>\n"
		f"\t\t%b1 = kw.get_weight @b1 : tensor<{n}xf32>\n"
		f"\t\t%h1 = kw.matmul %x, %w1 {{transpose_b = true}} : (tensor<{m}x{k}x{in_ty}>, tensor<{n}x{k}x{in_ty}>) -> tensor<{m}x{n}xf32>\n"
		f"\t\t%h2 = kw.bias_add %h1, %b1 : (tensor<{m}x{n}xf32>, tensor<{n}xf32>) -> tensor<{m}x{n}xf32>\n"
		f"\t\t%y = kw.relu %h2 : tensor<{m}x{n}xf32> -> tensor<{m}x{n}xf32>\n"
		f"\t\treturn %y : tensor<{m}x{n}xf32>\n"
		"\t}\n"
		"}\n"
	)


def make_f32_list(n: int, seed: int) -> List[float]:
	rng = random.Random(seed)
	return [rng.uniform(-0.25, 0.25) for _ in range(n)]


def write_f32_and_f16(fp32_path: pathlib.Path, fp16_path: pathlib.Path, vals: List[float]) -> None:
	"""先落盘 FP32 原始字节，再由同一份 FP32 列表派生 FP16 字节，保证跨精度数据同源。"""
	fp32_path.write_bytes(array.array("f", vals).tobytes())
	fp16_path.write_bytes(struct.pack(f"<{len(vals)}e", *vals))


def write_f32_both(fp32_path: pathlib.Path, fp16_path: pathlib.Path, vals: List[float]) -> None:
	"""Bias 权重在 A/B/C/D 四组中始终为 FP32，双目录写入完全相同的字节。"""
	raw = array.array("f", vals).tobytes()
	fp32_path.write_bytes(raw)
	fp16_path.write_bytes(raw)


def prepare_weights_raw(model_name: str, spec: Dict[str, object]) -> Tuple[pathlib.Path, pathlib.Path]:
	raw_fp32 = WORK_ROOT / model_name / "weights_raw" / "fp32"
	raw_fp16 = WORK_ROOT / model_name / "weights_raw" / "fp16"
	raw_fp32.mkdir(parents=True, exist_ok=True)
	raw_fp16.mkdir(parents=True, exist_ok=True)

	# 若已生成过同源原始文件则直接复用，保证重复跑实验与 nsys/ncu 使用完全一致的输入和权重。
	if (raw_fp32 / "x.bin").is_file() and (raw_fp16 / "x.bin").is_file():
		return raw_fp32, raw_fp16

	base_seed = int(spec["seed"])
	m, k, n = int(spec["m"]), int(spec["k"]), int(spec["n"])
	write_f32_and_f16(raw_fp32 / "x.bin", raw_fp16 / "x.bin", make_f32_list(m * k, base_seed + 1))

	if spec["kind"] == "mlp":
		h = int(spec["h"])
		write_f32_and_f16(raw_fp32 / "w1.bin", raw_fp16 / "w1.bin", make_f32_list(h * k, base_seed + 2))
		write_f32_both(raw_fp32 / "b1.bin", raw_fp16 / "b1.bin", make_f32_list(h, base_seed + 3))
		write_f32_and_f16(raw_fp32 / "w2.bin", raw_fp16 / "w2.bin", make_f32_list(n * h, base_seed + 4))
		write_f32_both(raw_fp32 / "b2.bin", raw_fp16 / "b2.bin", make_f32_list(n, base_seed + 5))
	else:
		write_f32_and_f16(raw_fp32 / "w1.bin", raw_fp16 / "w1.bin", make_f32_list(n * k, base_seed + 2))
		write_f32_both(raw_fp32 / "b1.bin", raw_fp16 / "b1.bin", make_f32_list(n, base_seed + 3))

	return raw_fp32, raw_fp16


def prepare_model_mlirs(model_name: str, spec: Dict[str, object]) -> Tuple[pathlib.Path, pathlib.Path]:
	if "fp32_mlir" in spec and "fp16_mlir" in spec:
		return pathlib.Path(spec["fp32_mlir"]), pathlib.Path(spec["fp16_mlir"])

	model_dir = WORK_ROOT / model_name / "models"
	model_dir.mkdir(parents=True, exist_ok=True)
	fp32_path = model_dir / f"{model_name}_fp32.mlir"
	fp16_path = model_dir / f"{model_name}_fp16_nk.mlir"

	if spec["kind"] == "mlp":
		m, k, h, n = int(spec["m"]), int(spec["k"]), int(spec["h"]), int(spec["n"])
		fp32_path.write_text(gen_mlp_mlir("fp32", m, k, h, n), encoding="utf-8")
		fp16_path.write_text(gen_mlp_mlir("fp16", m, k, h, n), encoding="utf-8")
	else:
		m, k, n = int(spec["m"]), int(spec["k"]), int(spec["n"])
		fp32_path.write_text(gen_linear_relu_mlir("fp32", m, k, n), encoding="utf-8")
		fp16_path.write_text(gen_linear_relu_mlir("fp16", m, k, n), encoding="utf-8")
	return fp32_path, fp16_path


def parse_ir_facts(ir_dir: pathlib.Path, stem: str) -> Dict[str, object]:
	kw_ir = (ir_dir / f"{stem}.kw.mlir").read_text(encoding="utf-8")
	rt_ir = (ir_dir / f"{stem}.kw_rt.mlir").read_text(encoding="utf-8")

	cands = re.findall(r'candidate\s*=\s*"([^"]+)"', kw_ir)
	prepacked = re.findall(r'kw\.weight\s+@([A-Za-z0-9_]+)\s*:[^\n]*transform\s*=\s*"transpose_2d"', kw_ir)
	allocs = len(re.findall(r"\bkw_rt\.alloc\b", rt_ir))
	kernels = len(re.findall(r"\bkw_rt\.(?:gemm|bias_add|relu|bias_relu|cast)\b", rt_ir))
	return {
		"candidates": "+".join(cands) if cands else "none",
		"prepacked_weights": "+".join(prepacked) if prepacked else "none",
		"ir_allocs": allocs,
		"ir_kernels": kernels,
	}


def compare_f32_bins(path_a: pathlib.Path, path_b: pathlib.Path) -> float:
	"""对比两份 FP32 输出二进制，同时检查非有限值（NaN/Inf），返回最大绝对误差。"""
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
		sys.stderr.write(f"[ablation] Command failed: {' '.join(cmd)}\n")
		if proc.stdout:
			sys.stderr.write(proc.stdout + "\n")
		if proc.stderr:
			sys.stderr.write(proc.stderr + "\n")
		raise RuntimeError("Subprocess failed")
	return proc.stdout


def main() -> int:
	if not KW_RUN.is_file():
		sys.stderr.write(f"[ablation] Missing {KW_RUN}. Please run scripts/02_build_and_check.sh first.\n")
		return 1

	RESULTS_DIR.mkdir(parents=True, exist_ok=True)
	WORK_ROOT.mkdir(parents=True, exist_ok=True)

	models: List[Tuple[str, Dict[str, object]]] = [
		("mlp_small", {
			"kind": "mlp", "m": 128, "k": 128, "h": 256, "n": 64, "seed": 2401,
			"fp32_mlir": KW_ROOT / "examples" / "02_mlp_2layer_fp32.mlir",
			"fp16_mlir": KW_ROOT / "examples" / "04_mlp_2layer_fp16_nk.mlir",
			"warmup": 50, "iters": 200, "rounds": 7,
		}),
		("mlp_odd", {
			"kind": "mlp", "m": 37, "k": 131, "h": 259, "n": 67, "seed": 2411,
			"fp32_mlir": KW_ROOT / "examples" / "03_mlp_2layer_odd_fp32.mlir",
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
		print(f"\n=== Preparing & Running Model: {model_name} ===")
		raw_fp32, raw_fp16 = prepare_weights_raw(model_name, spec)
		fp32_mlir, fp16_mlir = prepare_model_mlirs(model_name, spec)

		group_rows: Dict[str, Dict[str, object]] = {}
		out_bins: Dict[str, pathlib.Path] = {}

		for g_name, dtype, prepack, fuse in GROUPS:
			mlir_path = fp32_mlir if dtype == "fp32" else fp16_mlir
			raw_dir = raw_fp32 if dtype == "fp32" else raw_fp16
			pkg_dir = WORK_ROOT / model_name / f"group_{g_name}_pkg"
			ir_dir = WORK_ROOT / model_name / f"group_{g_name}_ir"
			out_bin = WORK_ROOT / model_name / f"group_{g_name}_out.bin"

			compile_cmd = [
				sys.executable, str(KWC_PY), str(mlir_path),
				"--weights-dir", str(raw_dir),
				"--out-dir", str(pkg_dir),
				"--dump-ir-dir", str(ir_dir),
				"--prepack" if prepack else "--no-prepack",
				"--fuse-bias-relu" if fuse else "--no-fuse-bias-relu",
			]
			run_cmd(compile_cmd)
			ir_facts = parse_ir_facts(ir_dir, mlir_path.stem)

			run_out = run_cmd([
				str(KW_RUN),
				"--model-dir", str(pkg_dir),
				"--input", str(raw_dir / "x.bin"),
				"--output", str(out_bin),
				"--warmup", str(spec["warmup"]),
				"--iters", str(spec["iters"]),
				"--rounds", str(spec["rounds"]),
			])
			m_stat = KW_RUN_RE.search(run_out)
			if not m_stat:
				raise RuntimeError(f"Failed to parse kw-run output: {run_out}")

			mean_ms = float(m_stat.group(1))
			median_ms = float(m_stat.group(2))
			min_ms = float(m_stat.group(3))
			max_ms = float(m_stat.group(4))

			row = {
				"model": model_name,
				"group": g_name,
				"dtype": dtype,
				"prepack": int(prepack),
				"fuse": int(fuse),
				"candidates": ir_facts["candidates"],
				"prepacked_weights": ir_facts["prepacked_weights"],
				"ir_allocs": ir_facts["ir_allocs"],
				"ir_kernels": ir_facts["ir_kernels"],
				"rounds": spec["rounds"],
				"warmup": spec["warmup"],
				"iters": spec["iters"],
				"median_ms": median_ms,
				"mean_ms": mean_ms,
				"min_ms": min_ms,
				"max_ms": max_ms,
				"speedup_vs_A": 1.0,
				"speedup_vs_B": 0.0,
				"speedup_vs_C": 0.0,
				"cross_max_abs_err": 0.0,
			}
			group_rows[g_name] = row
			out_bins[g_name] = out_bin
			print(
				f"  [{model_name} | Group {g_name}] median={median_ms:.4f} ms "
				f"(mean={mean_ms:.4f}, min={min_ms:.4f}, max={max_ms:.4f}) "
				f"allocs={row['ir_allocs']} kernels={row['ir_kernels']} cand={row['candidates']}"
			)

		# 数值一致性硬校验：B vs C 验证 FP16 tiled vs WMMA 在正常浮点累加误差内，C vs D 必须逐位一致。
		err_ab = compare_f32_bins(out_bins["A"], out_bins["B"])
		err_bc = compare_f32_bins(out_bins["B"], out_bins["C"])
		err_cd = compare_f32_bins(out_bins["C"], out_bins["D"])
		if err_cd != 0.0:
			raise RuntimeError(f"[{model_name}] Group C vs D is not bit-exact! max_abs_err={err_cd}")
		if err_bc > 5e-3:
			raise RuntimeError(f"[{model_name}] Group B vs C error too large: {err_bc}")

		med_a = float(group_rows["A"]["median_ms"])
		med_b = float(group_rows["B"]["median_ms"])
		med_c = float(group_rows["C"]["median_ms"])

		group_rows["B"]["cross_max_abs_err"] = err_ab
		group_rows["C"]["cross_max_abs_err"] = err_bc
		group_rows["D"]["cross_max_abs_err"] = err_cd

		for g_name in ("A", "B", "C", "D"):
			med = float(group_rows[g_name]["median_ms"])
			group_rows[g_name]["speedup_vs_A"] = med_a / med
			group_rows[g_name]["speedup_vs_B"] = med_b / med if g_name in ("B", "C", "D") else 0.0
			group_rows[g_name]["speedup_vs_C"] = med_c / med if g_name in ("C", "D") else 0.0
			rows.append(group_rows[g_name])

		print(
			f"  [VERIFY {model_name}] A vs B={err_ab:.3e}, B vs C={err_bc:.3e}, "
			f"C vs D={err_cd:.3e} (bit-exact) | B->C={med_b / med_c:.2f}x, "
			f"C->D={med_c / float(group_rows['D']['median_ms']):.2f}x"
		)

	csv_path = RESULTS_DIR / "ablation_latency.csv"
	fieldnames = list(rows[0].keys())
	with csv_path.open("w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		for r in rows:
			writer.writerow(r)

	print(f"\nSaved formal ablation CSV to: {csv_path}\n")
	print("| Model | Group | Candidates | Allocs | Kernels | Median (ms) | Mean (ms) | vs A | B->C | C->D |")
	print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
	for r in rows:
		sp_bc = f"{r['speedup_vs_B']:.2f}x" if r["group"] == "C" else "-"
		sp_cd = f"{r['speedup_vs_C']:.2f}x" if r["group"] == "D" else "-"
		print(
			f"| `{r['model']}` | {r['group']} | `{r['candidates']}` | "
			f"{r['ir_allocs']} | {r['ir_kernels']} | "
			f"{r['median_ms']:.4f} | {r['mean_ms']:.4f} | "
			f"{r['speedup_vs_A']:.2f}x | {sp_bc} | {sp_cd} |"
		)
	return 0


if __name__ == "__main__":
	sys.exit(main())
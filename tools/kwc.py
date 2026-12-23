#!/usr/bin/env python3
"""KernelWeave AOT 编译驱动：将静态 kw .mlir 与权重离线编译为 model.so + weights.bin/json。"""

import argparse
import array
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import struct
import hashlib
from typing import Any, Dict, List, Optional, Tuple


# 权重在 weights.bin 内的起始偏移统一按 256B 对齐，覆盖 float4(16B) 与 WMMA(32B) 对齐需求。
WEIGHT_ALIGN_BYTES = 256
KW_ABI_VERSION = 2

WORKSPACE_BYTES_RE = re.compile(r'kw\.workspace_bytes\s*=\s*(\d+)\s*:\s*i64')
KW_RT_ALLOC_RE = re.compile(r'\bkw_rt\.alloc\b')

DTYPE_TO_BYTES = {
	"f32": 4,
	"f16": 2,
}

# 匹配经 kw-opt 优化打印后的顶层权重声明；属性字典在全为默认值时会被 MLIR 省略，因此设为可选。
WEIGHT_RE = re.compile(
	r'kw\.weight\s+@([A-Za-z0-9_]+)\s*:\s*tensor<([^>]+)>(?:\s*\{([^}]*)\})?'
)

# 匹配 @forward 函数签名，同时兼容单返回值（-> tensor<...>）与多返回值（-> (tensor<...>, ...)）。
FUNC_RE = re.compile(
	r'func\.func\s+@forward\s*\(([^)]*)\)\s*->\s*(\([^)]*\)|tensor<[^>]+>)'
)

TENSOR_RE = re.compile(r'tensor<([^>]+)>')
ATTR_STR_RE = re.compile(r'([A-Za-z0-9_]+)\s*=\s*"([^"]*)"')


def align_up(value: int, alignment: int) -> int:
	return ((value + alignment - 1) // alignment) * alignment


def parse_tensor_spec(spec: str) -> Tuple[List[int], str]:
	"""将 '256x128xf32' 解析为 ([256, 128], 'f32')。"""
	parts = spec.strip().split("x")
	if len(parts) < 2:
		raise ValueError(f"Unsupported tensor spec (expected static dims + dtype): tensor<{spec}>")
	dtype = parts[-1]
	if dtype not in DTYPE_TO_BYTES:
		raise ValueError(f"Unsupported dtype '{dtype}' in tensor<{spec}>")
	shape = []
	for dim_str in parts[:-1]:
		if dim_str == "?":
			raise ValueError(f"Dynamic dimension is not supported in V1: tensor<{spec}>")
		dim = int(dim_str)
		if dim <= 0:
			raise ValueError(f"Non-positive dimension in tensor<{spec}>")
		shape.append(dim)
	return shape, dtype


def num_elements(shape: List[int]) -> int:
	total = 1
	for d in shape:
		total *= d
	return total


def parse_kw_ir_metadata(kw_mlir_text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
	"""从优化后的 kw IR 提取模型输入、输出及存活权重的完整元信息。"""
	func_match = FUNC_RE.search(kw_mlir_text)
	if not func_match:
		raise RuntimeError("Could not find 'func.func @forward(...)' in optimized kw IR")

	args_str, rets_str = func_match.group(1), func_match.group(2)

	inputs = []
	for idx, spec in enumerate(TENSOR_RE.findall(args_str)):
		shape, dtype = parse_tensor_spec(spec)
		inputs.append({
			"name": f"in{idx}",
			"dtype": dtype,
			"shape": shape,
		})

	outputs = []
	for idx, spec in enumerate(TENSOR_RE.findall(rets_str)):
		shape, dtype = parse_tensor_spec(spec)
		outputs.append({
			"name": f"out{idx}",
			"dtype": dtype,
			"shape": shape,
		})

	weights = []
	for match in WEIGHT_RE.finditer(kw_mlir_text):
		name = match.group(1)
		spec = match.group(2)
		attrs_str = match.group(3) or ""
		shape, dtype = parse_tensor_spec(spec)
		attrs = dict(ATTR_STR_RE.findall(attrs_str))
		default_layout = "1D" if len(shape) == 1 else "NK"
		weights.append({
			"name": name,
			"dtype": dtype,
			"shape": shape,
			"layout": attrs.get("layout", default_layout),
			"source": attrs.get("source", name),
			"transform": attrs.get("transform", "none"),
		})

	return inputs, outputs, weights


def transpose_2d_bytes(raw: bytes, src_rows: int, src_cols: int, elem_bytes: int) -> bytes:
	"""纯标准库 2D 字节转置：把行主序 [src_rows, src_cols] 重排为连续 [src_cols, src_rows]，供 V2 预打包复用。"""
	expected = src_rows * src_cols * elem_bytes
	if len(raw) != expected:
		raise ValueError(f"transpose_2d_bytes size mismatch: got {len(raw)}, expected {expected}")
	out = bytearray(expected)
	for r in range(src_rows):
		row_base = r * src_cols
		for c in range(src_cols):
			src_off = (row_base + c) * elem_bytes
			dst_off = (c * src_rows + r) * elem_bytes
			out[dst_off:dst_off + elem_bytes] = raw[src_off:src_off + elem_bytes]
	return bytes(out)


def generate_deterministic_bytes(n_elems: int, dtype: str, seed: int) -> bytes:
	"""在未提供外部权重目录时，按确定性种子生成可复现的 FP32/FP16 测试权重字节（纯标准库）。"""
	rng = random.Random(seed)
	if dtype == "f32":
		buf = array.array("f", (rng.uniform(-0.25, 0.25) for _ in range(n_elems)))
		return buf.tobytes()
	if dtype == "f16":
		# Python 3.8 标准库 struct 原生支持 IEEE-754 binary16 ('e')，零 NumPy 依赖。
		vals = [rng.uniform(-0.25, 0.25) for _ in range(n_elems)]
		return struct.pack(f"<{n_elems}e", *vals)
	raise ValueError(f"Unsupported dtype for --init-seed: {dtype}")

def derive_weight_seed(base_seed: int, source: str) -> int:
	"""基于 source 名称的 SHA-256 派生跨进程稳定种子（禁用带随机盐的内置 hash()），
	保证权重预打包或重排符号顺序后，同一 --init-seed 生成的原始权重字节完全一致。"""
	digest = hashlib.sha256(source.encode("utf-8")).digest()
	return base_seed + int.from_bytes(digest[:8], byteorder="little")


def pack_weights(
	weights_meta: List[Dict[str, Any]],
	weights_dir: Optional[pathlib.Path],
	init_seed: Optional[int],
	out_dir: pathlib.Path,
) -> Tuple[List[Dict[str, Any]], int]:
	"""按 256B 对齐打包所有存活权重至 weights.bin，并返回写入 weights.json 的条目列表。"""
	blob = bytearray() # 依次存放所有权重的实际二进制数据
	manifest_entries = [] # 记录每份权重的位置，长度和类型等信息，后续写入 weights.json

	for idx, w in enumerate(weights_meta):
		shape = w["shape"]
		dtype = w["dtype"]
		elem_bytes = DTYPE_TO_BYTES[dtype]
		n_elems = num_elements(shape)
		expected_nbytes = n_elems * elem_bytes
		transform = w["transform"]

		# 读取原始文件 
		if weights_dir is not None:
			src_path = weights_dir / f"{w['source']}.bin"
			if not src_path.is_file():
				raise FileNotFoundError(
					f"Missing raw weight file for @{w['name']} (source='{w['source']}'): {src_path}"
				)
			raw = src_path.read_bytes()
			if len(raw) != expected_nbytes:
				raise ValueError(
					f"Weight @{w['name']} byte size mismatch: file {src_path} has {len(raw)} bytes, "
					f"expected {expected_nbytes} for shape {shape} ({dtype})"
				)
		elif init_seed is not None:
			# 按原始权重 source 名称派生稳定种子，确保预打包增删/重排符号不改变原始权重数值。
			raw = generate_deterministic_bytes(n_elems, dtype, derive_weight_seed(init_seed, w["source"]))
		else:
			raise RuntimeError(
				"Model declares kw.weight entries; please pass either --weights-dir <dir> or --init-seed <int>"
			)

		if transform == "none":
			packed_bytes = raw
		elif transform == "transpose_2d":
			if len(shape) != 2:
				raise ValueError(f"transform='transpose_2d' requires 2D weight, got {shape}")
			# 注意这里的传参：编译期 IR 中记录的是转置后的目标 shape [K, N]，源文件布局为转置前的 [N, K]
			dst_rows, dst_cols = shape[0], shape[1]
			packed_bytes = transpose_2d_bytes(raw, dst_cols, dst_rows, elem_bytes)
		else:
			raise ValueError(f"Unsupported weight transform '{transform}' on @{w['name']}")

		aligned_offset = align_up(len(blob), WEIGHT_ALIGN_BYTES) # 256 对齐
		if aligned_offset > len(blob):
			blob.extend(b"\x00" * (aligned_offset - len(blob)))

		blob.extend(packed_bytes)
		manifest_entries.append({
			"name": w["name"],
			"dtype": dtype,
			"shape": shape,
			"layout": w["layout"],
			"offset": aligned_offset,
			"nbytes": expected_nbytes,
		})
	# 将所有权重依次写入同一个二进制文件，此时文件中已经没有了 source 和 transform
	(out_dir / "weights.bin").write_bytes(bytes(blob))
	return manifest_entries, len(blob)


def run_cmd(cmd: List[str], verbose: bool = False) -> None:
	if verbose:
		print("[kwc] RUN:", " ".join(cmd))
	proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
	if proc.returncode != 0:
		sys.stderr.write(f"[kwc] Command failed (rc={proc.returncode}): {' '.join(cmd)}\n")
		if proc.stdout:
			sys.stderr.write(f"--- stdout ---\n{proc.stdout}\n")
		if proc.stderr:
			sys.stderr.write(f"--- stderr ---\n{proc.stderr}\n")
		raise RuntimeError("Compilation step failed")


def resolve_tool(cli_path: Optional[str], default_candidates: List[str], tool_name: str) -> str:
	if cli_path:
		return cli_path
	for cand in default_candidates:
		if os.path.isabs(cand):
			if os.path.isfile(cand) and os.access(cand, os.X_OK):
				return cand
		else:
			found = shutil.which(cand)
			if found:
				return found
	raise FileNotFoundError(f"Could not locate required tool '{tool_name}'")

def parse_kw_rt_workspace_info(kw_rt_text: str) -> Tuple[int, int]:
	"""从规划后的 kw_rt IR 提取 workspace_bytes 与残留动态 kw_rt.alloc 数量。"""
	match = WORKSPACE_BYTES_RE.search(kw_rt_text)
	if not match:
		raise RuntimeError("Could not find 'kw.workspace_bytes' attribute in kw_rt IR")
	workspace_bytes = int(match.group(1))
	dynamic_allocs = len(KW_RT_ALLOC_RE.findall(kw_rt_text))
	return workspace_bytes, dynamic_allocs


def main() -> int:
	kw_root = pathlib.Path(__file__).resolve().parent.parent

	parser = argparse.ArgumentParser(description="KernelWeave AOT Compiler Driver (kwc)")
	parser.add_argument("input_mlir", type=pathlib.Path, help="Input static graph .mlir file")
	parser.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output package directory")
	parser.add_argument("--weights-dir", type=pathlib.Path, default=None, help="Directory with raw <source>.bin files")
	parser.add_argument("--init-seed", type=int, default=None, help="Generate deterministic FP32 weights if no --weights-dir")
	parser.add_argument("--kw-opt", type=str, default=None, help="Path to kw-opt binary")
	parser.add_argument("--runtime-dir", type=pathlib.Path, default=kw_root / "build" / "runtime", help="Directory containing libkernelweave_cuda_rt.so")
	parser.add_argument("--min-wmma-work", type=int, default=None, help="Override --kw-dispatch-gemm min-wmma-work threshold")
	parser.add_argument("--small-tile-dim-limit", type=int, default=None, help="Override --kw-dispatch-gemm small-tile-dim-limit")
	parser.add_argument("--gemm-policy", choices=["work", "linear-util", "power-util"], default=None, help="Override GEMM dispatch score policy passed to prepack and dispatch passes")
	parser.add_argument("--gemm-util-alpha", type=float, default=None, help="Override exponent alpha for --gemm-policy=power-util")
	parser.add_argument("--keep-temps", action="store_true", help="Keep intermediate .mlir/.ll/.o files in out-dir")
	parser.add_argument("--verbose", action="store_true", help="Print executed toolchain commands")
	parser.add_argument("--prepack", dest="prepack", action="store_true", help="Enable compile-time FP16 weight prepacking (--kw-prepack-weights)")
	parser.add_argument("--no-prepack", dest="prepack", action="store_false", help="Disable compile-time FP16 weight prepacking (default)")
	parser.set_defaults(prepack=False)
	parser.add_argument("--fuse-bias-relu", dest="fuse_bias_relu", action="store_true",
		help="Enable BiasAdd+ReLU graph fusion (--kw-fuse-bias-relu)")
	parser.add_argument("--no-fuse-bias-relu", dest="fuse_bias_relu", action="store_false",
		help="Disable BiasAdd+ReLU graph fusion (default)")
	parser.set_defaults(fuse_bias_relu=False)
	parser.add_argument("--fuse-bias-relu-cast", dest="fuse_bias_relu_cast", action="store_true",
		help="Enable BiasRelu+Cast(f32->f16) graph fusion (--kw-fuse-bias-relu-cast)")
	parser.add_argument("--no-fuse-bias-relu-cast", dest="fuse_bias_relu_cast", action="store_false",
		help="Disable BiasRelu+Cast(f32->f16) graph fusion (default)")
	parser.set_defaults(fuse_bias_relu_cast=False)
	parser.add_argument("--fuse-silu-mul", dest="fuse_silu_mul", action="store_true",
		help="Enable SiLU+Mul graph fusion (--kw-fuse-silu-mul)")
	parser.add_argument("--no-fuse-silu-mul", dest="fuse_silu_mul", action="store_false",
		help="Disable SiLU+Mul graph fusion (default)")
	parser.set_defaults(fuse_silu_mul=False)
	parser.add_argument("--dump-ir-dir", type=pathlib.Path, default=None, help="Dump exact pipeline .kw.mlir/.kw_rt.mlir/.ll into this directory")
	parser.add_argument(
		"--plan-memory-mode",
		choices=["none", "linear", "reuse"],
		default="none",
		help="Static workspace memory planning mode (--kw-plan-memory=mode=...)",
	)
	args = parser.parse_args()

	if not args.input_mlir.is_file():
		sys.stderr.write(f"[kwc] Input MLIR not found: {args.input_mlir}\n")
		return 1

	kw_opt = resolve_tool(
		args.kw_opt,
		[str(kw_root / "build" / "compiler" / "bin" / "kw-opt"), "kw-opt"],
		"kw-opt",
	)
	mlir_translate = resolve_tool(None, ["mlir-translate", "/usr/lib/llvm-18/bin/mlir-translate"], "mlir-translate")
	llc = resolve_tool(None, ["llc", "/usr/lib/llvm-18/bin/llc"], "llc")
	cxx = resolve_tool(None, ["g++", "/usr/bin/g++"], "g++")

	runtime_dir = args.runtime_dir.resolve()
	runtime_so = runtime_dir / "libkernelweave_cuda_rt.so"
	if not runtime_so.is_file():
		sys.stderr.write(f"[kwc] Runtime library not found: {runtime_so}\n")
		return 1

	out_dir = args.out_dir.resolve()
	out_dir.mkdir(parents=True, exist_ok=True)

	kw_ir_path = out_dir / "model.kw.mlir"
	kw_rt_ir_path = out_dir / "model.kw_rt.mlir"
	llvm_mlir_path = out_dir / "model.llvm.mlir"
	ll_path = out_dir / "model.ll"
	obj_path = out_dir / "model.o"
	so_path = out_dir / "model.so"

	# 组装共享策略参数，同步透传给 --kw-prepack-weights 与 --kw-dispatch-gemm，避免两边阈值不一致。
	policy_opts = []
	if args.min_wmma_work is not None:
		policy_opts.append(f"min-wmma-work={args.min_wmma_work}")
	if args.small_tile_dim_limit is not None:
		policy_opts.append(f"small-tile-dim-limit={args.small_tile_dim_limit}")
	if args.gemm_policy is not None:
		policy_opts.append(f"gemm-policy={args.gemm_policy}")
	if args.gemm_util_alpha is not None:
		policy_opts.append(f"gemm-util-alpha={args.gemm_util_alpha}")

	dispatch_flag = "--kw-dispatch-gemm"
	if policy_opts:
		dispatch_flag = f"--kw-dispatch-gemm={' '.join(policy_opts)}"

	# 第 1 步：图校验 -> 规范化/CSE -> [可选预打包 -> 规范化 -> 死符号清理] -> [可选融合] -> 候选分发。
	mid_passes = ["--kw-verify-graph", "--canonicalize", "--cse"]
	if args.prepack:
		prepack_flag = "--kw-prepack-weights"
		if policy_opts:
			prepack_flag = f"--kw-prepack-weights={' '.join(policy_opts)}"
		mid_passes.extend([prepack_flag, "--canonicalize", "--symbol-dce"])
	else:
		mid_passes.append("--symbol-dce")
	if args.fuse_bias_relu:
		mid_passes.append("--kw-fuse-bias-relu")
	if args.fuse_bias_relu_cast:
		mid_passes.append("--kw-fuse-bias-relu-cast")
	if args.fuse_silu_mul:
		mid_passes.append("--kw-fuse-silu-mul")
	mid_passes.append(dispatch_flag)

	run_cmd(
		[kw_opt, str(args.input_mlir)] + mid_passes + ["-o", str(kw_ir_path)],
		verbose=args.verbose,
	)

	# 第 2 步：解析第 1 层 IR，仅打包存活的权重并先写出 weights.bin（weights.json 需等显存规划结束后生成）。
	kw_ir_text = kw_ir_path.read_text(encoding="utf-8")
	inputs_meta, outputs_meta, weights_meta = parse_kw_ir_metadata(kw_ir_text)
	manifest_weights, total_blob_bytes = pack_weights(
		weights_meta=weights_meta,
		weights_dir=args.weights_dir,
		init_seed=args.init_seed,
		out_dir=out_dir,
	)

	# 第 3 步：统一执行 kw -> kw_rt -> PlanMemoryPass 并产出 model.kw_rt.mlir，
	# 确保 weights.json、Dump IR 与最终 model.so 来自完全同一份规划结果。
	run_cmd(
		[
			kw_opt,
			str(kw_ir_path),
			"--kw-lower-to-rt",
			f"--kw-plan-memory=mode={args.plan_memory_mode}",
			"-o",
			str(kw_rt_ir_path),
		],
		verbose=args.verbose,
	)
	kw_rt_text = kw_rt_ir_path.read_text(encoding="utf-8")
	workspace_bytes, dynamic_allocs = parse_kw_rt_workspace_info(kw_rt_text)
	if args.plan_memory_mode != "none" and dynamic_allocs != 0:
		raise RuntimeError(
			f"Static memory plan mode '{args.plan_memory_mode}' left {dynamic_allocs} dynamic kw_rt.alloc op(s)"
		)

	manifest = {
		"version": 1,
		"abi_version": KW_ABI_VERSION,
		"memory_plan_mode": args.plan_memory_mode,
		"workspace_bytes": workspace_bytes,
		"dynamic_allocs": dynamic_allocs,
		"bin_file": "weights.bin",
		"total_bytes": total_blob_bytes,
		"inputs": inputs_meta,
		"outputs": outputs_meta,
		"weights": manifest_weights,
	}
	(out_dir / "weights.json").write_text(
		json.dumps(manifest, indent=2) + "\n",
		encoding="utf-8",
	)

	# 第 4 步：从同一份 model.kw_rt.mlir 降级到 LLVM Dialect，再翻译为标准 LLVM IR (.ll)。
	run_cmd(
		[kw_opt, str(kw_rt_ir_path), "--kw-lower-to-llvm", "-o", str(llvm_mlir_path)],
		verbose=args.verbose,
	)
	run_cmd(
		[mlir_translate, "--mlir-to-llvmir", str(llvm_mlir_path), "-o", str(ll_path)],
		verbose=args.verbose,
	)

	# 第 5 步：LLVM IR -> PIC 目标文件 (.o)；-relocation-model=pic 是生成 Linux .so 动态库的硬性要求。
	run_cmd(
		[llc, "-relocation-model=pic", "-filetype=obj", "-O3", str(ll_path), "-o", str(obj_path)],
		verbose=args.verbose,
	)

	# 第 6 步：链接生成最终 model.so，并把 libkernelweave_cuda_rt.so 所在目录写入 RPATH，
	# 使外部纯 C++ 进程 dlopen("model.so") 时自动找到运行库，无需手动配 LD_LIBRARY_PATH。
	run_cmd(
		[
			cxx,
			"-shared",
			str(obj_path),
			f"-L{runtime_dir}",
			f"-Wl,-rpath,{runtime_dir}",
			"-lkernelweave_cuda_rt",
			"-o",
			str(so_path),
		],
		verbose=args.verbose,
	)

	if args.dump_ir_dir is not None:
		dump_dir = args.dump_ir_dir.resolve()
		dump_dir.mkdir(parents=True, exist_ok=True)
		stem = args.input_mlir.stem
		shutil.copy2(kw_ir_path, dump_dir / f"{stem}.kw.mlir")
		shutil.copy2(kw_rt_ir_path, dump_dir / f"{stem}.kw_rt.mlir")
		shutil.copy2(ll_path, dump_dir / f"{stem}.ll")

	if not args.keep_temps:
		for temp_file in (kw_ir_path, kw_rt_ir_path, llvm_mlir_path, ll_path, obj_path):
			if temp_file.exists():
				temp_file.unlink()

	print(
		f"[kwc] Built {so_path} "
		f"(inputs={len(inputs_meta)}, outputs={len(outputs_meta)}, "
		f"weights={len(manifest_weights)}, weights_bin={total_blob_bytes} B, "
		f"plan={args.plan_memory_mode}, workspace={workspace_bytes} B, dyn_allocs={dynamic_allocs})"
	)
	return 0


if __name__ == "__main__":
	sys.exit(main())
#!/usr/bin/env bash
set -euo pipefail

# Profiling 绝不套 scripts/01_env.sh，中间文件放在 Linux 原生 /tmp/，避免 DrvFs 与环境变量干扰 CUPTI。
kw_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
rt_so="$kw_root/build/runtime/libkernelweave_cuda_rt.so"
kw_run="$kw_root/build/runtime/kw-run"
cublas_bench="$kw_root/build/ablation_v3_4/bench_cublas_gemm"
e2e_root="$kw_root/build/ablation_v3_4/e2e"
out_root="$kw_root/experiments/04_v3_4_external_baselines/results/profile"
tmp_nsys="/tmp/kw_nsys_v3_4"

nvcc_bin="$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)"
nsys_bin="$(command -v nsys || echo /usr/local/bin/nsys)"
cuobjdump_bin="$(command -v cuobjdump || echo /usr/local/cuda/bin/cuobjdump)"
pt_python="/home/laojiao/miniconda3/envs/triton/bin/python"

mkdir -p "$tmp_nsys" "$out_root"

for f in "$rt_so" "$kw_run" "$cublas_bench" "$nvcc_bin" "$nsys_bin" "$cuobjdump_bin" "$pt_python"; do
	if [[ ! -e "$f" ]]; then
		echo "[profile-v3.4] Missing required artifact: $f" >&2
		exit 1
	fi
done
if [[ ! -d "$e2e_root/mlp_512/pkg_v3_reuse" ]]; then
	echo "[profile-v3.4] Missing e2e packages under $e2e_root. Run bench_e2e_vs_pytorch.py first." >&2
	exit 1
fi

echo "[1/5] cuobjdump static resource usage ..."
"$cuobjdump_bin" --dump-resource-usage "$rt_so" > "$out_root/cuobjdump_resources.txt"

echo "[2/5] ptxas -v direct register spill check (matching runtime CMake flags) ..."
: > "$out_root/ptxas_resource_usage.txt"
for cu_name in gemm_kernels.cu elemwise_kernels.cu softmax_kernels.cu; do
	cu_src="$kw_root/lib/Runtime/kernels/$cu_name"
	cu_obj="$tmp_nsys/${cu_name}.o"
	{
		echo "=== $cu_name ==="
		"$nvcc_bin" -Dkernelweave_cuda_rt_EXPORTS -I"$kw_root/include" \
			-O3 -DNDEBUG -std=c++17 \
			--generate-code=arch=compute_120,code=[compute_120,sm_120] \
			-Xcompiler=-fPIC -Xptxas=-v \
			-x cu -c "$cu_src" -o "$cu_obj"
	} >> "$out_root/ptxas_resource_usage.txt" 2>&1
done

run_nsys_export() {
	local tag="$1"
	local extra_flags="$2"
	shift 2

	local rep_prefix="$tmp_nsys/$tag"
	local tmp_csv_prefix="$tmp_nsys/${tag}_out"
	local dst_prefix="$out_root/$tag"

	rm -f "${rep_prefix}.nsys-rep" "${rep_prefix}.sqlite"
	rm -f "${tmp_csv_prefix}_cuda_gpu_kern_sum.csv" "${tmp_csv_prefix}_cuda_api_sum.csv"
	rm -f "${dst_prefix}_cuda_gpu_kern_sum.csv" "${dst_prefix}_cuda_api_sum.csv"

	echo "  [nsys] $tag ..."
	local cmd=("$nsys_bin" profile --force-overwrite=true)
	if [[ -n "$extra_flags" ]]; then
		# shellcheck disable=SC2206
		cmd+=($extra_flags)
	else
		cmd+=(--trace=cuda)
	fi
	cmd+=(-o "$rep_prefix" "$@")
	"${cmd[@]}" >/dev/null

	"$nsys_bin" stats \
		--report cuda_gpu_kern_sum,cuda_api_sum \
		--format csv \
		--force-export=true \
		--force-overwrite=true \
		-o "$tmp_csv_prefix" \
		"${rep_prefix}.nsys-rep" >/dev/null

	cp "${tmp_csv_prefix}_cuda_gpu_kern_sum.csv" "${dst_prefix}_cuda_gpu_kern_sum.csv"
	cp "${tmp_csv_prefix}_cuda_api_sum.csv" "${dst_prefix}_cuda_api_sum.csv"
}

# 生成统一的 PyTorch Eager/Graph 采集脚本，直接复用 bench_e2e_vs_pytorch.py 的模型构造与种子逻辑。
pt_script="$tmp_nsys/pt_profile_runner.py"
cat > "$pt_script" <<'PY'
import pathlib
import sys
import torch

kw_root = pathlib.Path(sys.argv[1])
model_name = sys.argv[2]
exec_mode = sys.argv[3]
hash_log = pathlib.Path(sys.argv[4])

exp_dir = kw_root / "experiments" / "04_v3_4_external_baselines"
sys.path.insert(0, str(exp_dir))
from bench_e2e_vs_pytorch import build_single_model_and_input  # noqa: E402

name, mod, x, in_shape, warmup, iters, seed, w_sha, x_sha = build_single_model_and_input(model_name)
with hash_log.open("a", encoding="utf-8") as f:
	f.write(f"{name}\t{exec_mode}\tseed={seed}\tweights_sha256={w_sha}\tinput_sha256={x_sha}\n")

with torch.inference_mode():
	pt_ref = mod(x).clone()
torch.cuda.synchronize()

cudart = torch.cuda.cudart()

if exec_mode == "eager":
	stream = torch.cuda.Stream()
	stream.wait_stream(torch.cuda.current_stream())
	with torch.inference_mode(), torch.cuda.stream(stream):
		for _ in range(10):
			_ = mod(x)
		stream.synchronize()

		# 仅在稳态 20 次前向窗口内打开 Profiler，避免初始化与随机数生成核污染统计。
		cudart.cudaProfilerStart()
		torch.cuda.nvtx.range_push("pt_eager_steady")
		for _ in range(20):
			_ = mod(x)
		stream.synchronize()
		torch.cuda.nvtx.range_pop()
		cudart.cudaProfilerStop()
elif exec_mode == "graph":
	stream = torch.cuda.Stream()
	stream.wait_stream(torch.cuda.current_stream())
	with torch.inference_mode(), torch.cuda.stream(stream):
		for _ in range(5):
			_ = mod(x)
	torch.cuda.current_stream().wait_stream(stream)
	torch.cuda.synchronize()

	graph = torch.cuda.CUDAGraph()
	with torch.inference_mode(), torch.cuda.graph(graph, stream=stream):
		static_out = mod(x)

	# 哨兵覆写并真实回放验证后再进入稳态 Profiling 窗口。
	with torch.inference_mode(), torch.cuda.stream(stream):
		static_out.fill_(-999.0)
		graph.replay()
		stream.synchronize()
		if not torch.isfinite(static_out.float()).all():
			raise RuntimeError(f"[{name}] PyTorch CUDA Graph replay non-finite!")
		if not torch.allclose(static_out.float(), pt_ref.float(), atol=2e-3, rtol=2e-3):
			err = float((static_out.float() - pt_ref.float()).abs().max().item())
			raise RuntimeError(f"[{name}] PyTorch CUDA Graph replay mismatch: {err:.3e}")

		for _ in range(10):
			graph.replay()
		stream.synchronize()

		cudart.cudaProfilerStart()
		torch.cuda.nvtx.range_push("pt_graph_steady_replay")
		for _ in range(20):
			graph.replay()
		stream.synchronize()
		torch.cuda.nvtx.range_pop()
		cudart.cudaProfilerStop()
else:
	raise ValueError(f"Unsupported exec_mode: {exec_mode}")
PY

: > "$out_root/model_hashes.txt"

echo "[3/5] Single-op nsys captures (linear_2048 & decode_m16, FP32-out eager) ..."
run_nsys_export "op_linear_2048_kw" "" \
	"$cublas_bench" --skip-fp16-out --only-exec eager --filter linear_2048 --only-path kw_kn
run_nsys_export "op_linear_2048_lt" "" \
	"$cublas_bench" --skip-fp16-out --only-exec eager --filter linear_2048 --only-path cublaslt_kn
run_nsys_export "op_decode_m16_kw" "" \
	"$cublas_bench" --skip-fp16-out --only-exec eager --filter decode_m16 --only-path kw_kn
run_nsys_export "op_decode_m16_lt_nk" "" \
	"$cublas_bench" --skip-fp16-out --only-exec eager --filter decode_m16 --only-path cublaslt_nk

echo "[4/5] Full-graph nsys captures (mlp_512, swiglu_ffn_res, linear_2048; incl. PyTorch Graph node trace) ..."
for model in mlp_512 swiglu_ffn_res; do
	tag_base="$model"
	if [[ "$model" == "swiglu_ffn_res" ]]; then
		tag_base="swiglu"
	fi
	run_nsys_export "e2e_${tag_base}_kw_v2" "" \
		"$kw_run" --model-dir "$e2e_root/$model/pkg_v2_none" --input "$e2e_root/$model/x.bin" \
		--warmup 10 --iters 20 --rounds 1
	run_nsys_export "e2e_${tag_base}_kw_v3_graph" "--trace=cuda --cuda-graph-trace=node" \
		"$kw_run" --model-dir "$e2e_root/$model/pkg_v3_reuse" --input "$e2e_root/$model/x.bin" \
		--warmup 10 --iters 20 --rounds 1 --cuda-graph
	run_nsys_export "e2e_${tag_base}_pt_eager" "--trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop" \
		"$pt_python" "$pt_script" "$kw_root" "$model" eager "$out_root/model_hashes.txt"
	run_nsys_export "e2e_${tag_base}_pt_graph" "--trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop" \
		"$pt_python" "$pt_script" "$kw_root" "$model" graph "$out_root/model_hashes.txt"
done

run_nsys_export "e2e_linear_2048_kw_v3_graph" "--trace=cuda --cuda-graph-trace=node" \
	"$kw_run" --model-dir "$e2e_root/linear_2048/pkg_v3_reuse" --input "$e2e_root/linear_2048/x.bin" \
	--warmup 10 --iters 20 --rounds 1 --cuda-graph
run_nsys_export "e2e_linear_2048_pt_eager" "--trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop" \
	"$pt_python" "$pt_script" "$kw_root" linear_2048 eager "$out_root/model_hashes.txt"
run_nsys_export "e2e_linear_2048_pt_graph" "--trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop" \
	"$pt_python" "$pt_script" "$kw_root" linear_2048 graph "$out_root/model_hashes.txt"

echo "[5/5] Summarizing steady Graph replays, edges and kernels ..."
"$pt_python" "$(dirname -- "${BASH_SOURCE[0]}")/summarize_graph_timeline.py" \
	--sqlite-dir "$tmp_nsys" --out-dir "$out_root"
echo "[profile-v3.4] Saved resources, hashes, Graph summaries and 15 pairs of nsys CSVs under: $out_root"

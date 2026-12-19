#!/usr/bin/env bash
set -euo pipefail

# 注意：Profiling 绝不套 scripts/01_env.sh，避免其将 TMPDIR 改到 /mnt/e（DrvFs）
# 或清空 LD_LIBRARY_PATH 导致 CUPTI 注入静默失效；kw-run 靠 RPATH 自找运行库。
kw_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
kw_run="$kw_root/build/runtime/kw-run"
rt_so="$kw_root/build/runtime/libkernelweave_cuda_rt.so"
ablation_root="$kw_root/build/ablation"
out_root="$kw_root/experiments/01_v2_ablation/results"
tmp_nsys="/tmp/kw_nsys"
nsys_bin="$(command -v nsys || echo /usr/local/bin/nsys)"
ncu_bin="$(command -v ncu || echo /usr/local/cuda-12.8/bin/ncu)"
cuobjdump_bin="$(command -v cuobjdump || echo /usr/local/cuda/bin/cuobjdump)"

mkdir -p "$tmp_nsys" "$out_root/nsys" "$out_root/ncu"

if [[ ! -x "$kw_run" ]]; then
	echo "[profile] Missing $kw_run. Run scripts/02_build_and_check.sh first." >&2
	exit 1
fi
if [[ ! -d "$ablation_root/mlp_small/group_D_pkg" ]]; then
	echo "[profile] Missing compiled ablation packages. Run run_ablation.py first." >&2
	exit 1
fi

echo "=== [1/3] Collecting Nsight Systems (nsys) Kernel & CUDA API Summaries ==="
# 固定 warmup=10, iters=20, rounds=1 -> 加上第 5 步 1 次验证前向，每组精确执行 31 次 kw_model_forward。
for model in mlp_small mlp_odd mlp_512 linear_2048; do
	in_bin="$ablation_root/$model/weights_raw/fp16/x.bin"
	for group in B C D; do
		pkg_dir="$ablation_root/$model/group_${group}_pkg"
		rep_prefix="$tmp_nsys/${model}_group_${group}"
		tmp_csv_prefix="$tmp_nsys/${model}_group_${group}_out"
		csv_prefix="$out_root/nsys/${model}_group_${group}"

		# nsys stats 默认不覆盖已有 CSV，先清理旧输出并先在 /tmp 生成再拷贝回仓库目录。
		rm -f "${tmp_csv_prefix}_cuda_gpu_kern_sum.csv" "${tmp_csv_prefix}_cuda_api_sum.csv"
		rm -f "${csv_prefix}_cuda_gpu_kern_sum.csv" "${csv_prefix}_cuda_api_sum.csv"

		echo "  [nsys] $model Group $group ..."
		"$nsys_bin" profile \
			--trace=cuda \
			--force-overwrite=true \
			-o "$rep_prefix" \
			"$kw_run" \
			--model-dir "$pkg_dir" \
			--input "$in_bin" \
			--warmup 10 --iters 20 --rounds 1 >/dev/null

		"$nsys_bin" stats \
			--report cuda_gpu_kern_sum,cuda_api_sum \
			--format csv \
			--force-export=true \
			--force-overwrite=true \
			-o "$tmp_csv_prefix" \
			"${rep_prefix}.nsys-rep" >/dev/null

		cp "${tmp_csv_prefix}_cuda_gpu_kern_sum.csv" "${csv_prefix}_cuda_gpu_kern_sum.csv"
		cp "${tmp_csv_prefix}_cuda_api_sum.csv" "${csv_prefix}_cuda_api_sum.csv"

		if [[ ! -s "${csv_prefix}_cuda_gpu_kern_sum.csv" ]]; then
			echo "  [nsys] ERROR: empty kernel summary for $model Group $group" >&2
			exit 1
		fi
	done
done
echo "[nsys] All 12 kernel & API CSV summaries saved under: $out_root/nsys/"

echo "=== [2/3] Dumping sm_120 SASS Resource Usage (cuobjdump) ==="
if [[ -x "$cuobjdump_bin" && -f "$rt_so" ]]; then
	"$cuobjdump_bin" --dump-resource-usage "$rt_so" > "$out_root/resource_usage_sm120.txt"
	echo "[cuobjdump] Saved register/SMEM resource usage to: $out_root/resource_usage_sm120.txt"
fi

echo "=== [3/3] Probing Nsight Compute (ncu) Hardware Counters ==="
rm -f "$out_root/ncu/"*.err.log "$out_root/ncu/"*.csv
ncu_metrics="gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active"

if [[ -x "$ncu_bin" ]]; then
	ncu_ok=1
	for target in "mlp_512:C" "mlp_512:D" "linear_2048:B" "linear_2048:C" "linear_2048:D"; do
		model="${target%%:*}"
		group="${target##*:}"
		in_bin="$ablation_root/$model/weights_raw/fp16/x.bin"
		pkg_dir="$ablation_root/$model/group_${group}_pkg"
		csv_file="$out_root/ncu/${model}_group_${group}.csv"
		err_log="$out_root/ncu/${model}_group_${group}.err.log"

		echo "  [ncu] $model Group $group ..."
		if "$ncu_bin" \
			--metrics "$ncu_metrics" \
			--csv \
			--target-processes all \
			"$kw_run" \
			--model-dir "$pkg_dir" \
			--input "$in_bin" \
			--warmup 0 --iters 0 --rounds 1 \
			> "$csv_file" 2> "$err_log"; then
			rm -f "$err_log"
		else
			ncu_ok=0
			if grep -q "ERR_NVGPUCTRPERM" "$csv_file" "$err_log" 2>/dev/null; then
				echo "  [ncu] WSL2 提示 ERR_NVGPUCTRPERM（Windows 侧 NVIDIA 控制面板未放开性能计数器权限），已跳过 ncu。"
				rm -f "$csv_file" "$err_log"
				break
			elif grep -q "LibraryNotLoaded" "$csv_file" "$err_log" 2>/dev/null; then
				echo "  [ncu] WSL2 驱动未暴露 sm_120 硬件计数器库（LibraryNotLoaded），已跳过 ncu；以 nsys + cuobjdump 实测数据为准。"
				rm -f "$csv_file" "$err_log"
				break
			else
				echo "  [ncu] 采集失败，详见 $csv_file / $err_log"
			fi
		fi
	done
	if [[ "$ncu_ok" -eq 1 ]]; then
		echo "[ncu] CSV metrics saved under: $out_root/ncu/"
	fi
fi

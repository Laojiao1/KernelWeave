#!/usr/bin/env bash
set -euo pipefail

# 注意：Profiling 绝不能套 scripts/01_env.sh，中间文件放在 Linux 原生 /tmp/，避免 DrvFs 与环境变量干扰 CUPTI。
kw_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
kw_run="$kw_root/build/runtime/kw-run"
ablation_root="$kw_root/build/ablation_v3_1"
v2_ablation_root="$kw_root/build/ablation"
out_root="$kw_root/experiments/02_v3_1_memory_plan_ablation/results/nsys"
tmp_nsys="/tmp/kw_nsys_v3_1"
nsys_bin="$(command -v nsys || echo /usr/local/bin/nsys)"

mkdir -p "$tmp_nsys" "$out_root"

if [[ ! -x "$kw_run" ]]; then
	echo "[profile-v3.1] Missing $kw_run. Run scripts/02_build_and_check.sh first." >&2
	exit 1
fi
if [[ ! -d "$ablation_root/mlp_small/plan_reuse_pkg" ]]; then
	echo "[profile-v3.1] Missing compiled packages. Run run_memory_ablation.py first." >&2
	exit 1
fi

# 固定 warmup=10, iters=20, rounds=1 -> D/E/F 执行 31 次前向；G 先 1 次 eager 验证 + 1 次捕获 + 31 次 GraphLaunch。
for model in mlp_small mlp_512; do
	in_bin="$v2_ablation_root/$model/weights_raw/fp16/x.bin"
	if [[ ! -f "$in_bin" ]]; then
		in_bin="$ablation_root/$model/weights_raw/fp16/x.bin"
	fi
	for entry in "D:none:" "E:linear:" "F:reuse:" "G:reuse:--cuda-graph"; do
		IFS=":" read -r group plan_mode extra_flag <<< "$entry"
		pkg_dir="$ablation_root/$model/plan_${plan_mode}_pkg"
		rep_prefix="$tmp_nsys/${model}_group_${group}"
		tmp_csv_prefix="$tmp_nsys/${model}_group_${group}_out"
		csv_prefix="$out_root/${model}_group_${group}"

		rm -f "${tmp_csv_prefix}_cuda_gpu_kern_sum.csv" "${tmp_csv_prefix}_cuda_api_sum.csv"
		rm -f "${csv_prefix}_cuda_gpu_kern_sum.csv" "${csv_prefix}_cuda_api_sum.csv"

		echo "  [nsys] $model Group $group (mode=$plan_mode ${extra_flag:-eager}) ..."
		cmd=("$nsys_bin" profile --trace=cuda --force-overwrite=true -o "$rep_prefix"
			"$kw_run" --model-dir "$pkg_dir" --input "$in_bin"
			--warmup 10 --iters 20 --rounds 1)
		if [[ -n "$extra_flag" ]]; then
			cmd+=("$extra_flag")
		fi
		"${cmd[@]}" >/dev/null

		"$nsys_bin" stats \
			--report cuda_gpu_kern_sum,cuda_api_sum \
			--format csv \
			--force-export=true \
			--force-overwrite=true \
			-o "$tmp_csv_prefix" \
			"${rep_prefix}.nsys-rep" >/dev/null

		cp "${tmp_csv_prefix}_cuda_gpu_kern_sum.csv" "${csv_prefix}_cuda_gpu_kern_sum.csv"
		cp "${tmp_csv_prefix}_cuda_api_sum.csv" "${csv_prefix}_cuda_api_sum.csv"
	done
done

echo "[profile-v3.1] Saved all 8 kernel & API CSV summaries under: $out_root"
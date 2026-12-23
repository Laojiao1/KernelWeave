#!/usr/bin/env bash
set -euo pipefail

KW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP_DIR="${KW_ROOT}/experiments/04_v3_4_external_baselines"
OUT_DIR="${EXP_DIR}/results"
BUILD_DIR="${KW_ROOT}/build/ablation_v3_4"
BIN="${BUILD_DIR}/bench_cublas_gemm"
RT_DIR="${KW_ROOT}/build/runtime"

if [[ ! -f "${RT_DIR}/libkernelweave_cuda_rt.so" ]]; then
	echo "[ERR] Missing ${RT_DIR}/libkernelweave_cuda_rt.so, run scripts/02_build_and_check.sh first." >&2
	exit 1
fi

mkdir -p "${BUILD_DIR}" "${OUT_DIR}"

/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_120 \
	-I"${KW_ROOT}/include" \
	"${EXP_DIR}/bench_cublas_gemm.cu" \
	-L"${RT_DIR}" -Xlinker -rpath="${RT_DIR}" \
	-lkernelweave_cuda_rt -lcublas -lcublasLt \
	-o "${BIN}"

"${BIN}" --out-dir "${OUT_DIR}" "$@"

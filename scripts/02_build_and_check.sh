#!/usr/bin/env bash
set -euo pipefail

kw_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" != --inside-clean-env ]]; then
    exec /bin/bash "$kw_root/scripts/01_env.sh" \
        /bin/bash "$kw_root/scripts/02_build_and_check.sh" --inside-clean-env
fi

cd "$kw_root"

echo "=== [1/6] Configure & Build MLIR Compiler (build/compiler) ==="
cmake -S "$kw_root" -B "$kw_root/build/compiler" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/usr/bin/gcc \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja \
    -DLLVM_DIR="$LLVM_DIR" -DMLIR_DIR="$MLIR_DIR" \
    -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build "$kw_root/build/compiler" --parallel 2

echo "=== [2/6] Run MLIR lit Tests (check-kw) ==="
cmake --build "$kw_root/build/compiler" --target check-kw

echo "=== [3/6] Configure & Build CUDA Runtime (build/runtime) ==="
cmake -S "$kw_root/runtime" -B "$kw_root/build/runtime" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja
cmake --build "$kw_root/build/runtime" --parallel 2

echo "=== [4/6] Run Standalone GPU Runtime Unit Test ==="
"$kw_root/build/runtime/test_cuda_rt"

echo "=== [5/6] Run V1 End-to-End AOT GPU Verification (kwc -> model.so -> kw-run) ==="
"$kw_root/build/runtime/test_v1_e2e"
"$kw_root/build/runtime/test_v2_fp16_e2e"
python3 "$kw_root/tests/e2e/test_kwc_seed_stability.py"

echo "=== [6/6] Dump Example IRs to ir_dumps/ ==="
mkdir -p "$kw_root/ir_dumps"
for mlir_file in "$kw_root"/examples/*.mlir; do
	[ -e "$mlir_file" ] || continue
	base_name="$(basename "$mlir_file" .mlir)"
	# 保存第 1 层 kw 分发后 IR，方便核对图校验与候选 kernel 策略标注
	"$kw_root/build/compiler/bin/kw-opt" "$mlir_file" \
		--kw-verify-graph --kw-dispatch-gemm \
		> "$kw_root/ir_dumps/${base_name}.kw.mlir"
	# 保存第 2 层 kw_rt IR，方便核对显存分配、算子分发与释放顺序
	"$kw_root/build/compiler/bin/kw-opt" "$mlir_file" \
		--kw-verify-graph --kw-dispatch-gemm --kw-lower-to-rt \
		> "$kw_root/ir_dumps/${base_name}.kw_rt.mlir"
	# 保存标准 LLVM IR，方便核对 80B KwTensorDesc 打包与 C ABI 导出入口
	"$kw_root/build/compiler/bin/kw-opt" "$mlir_file" \
		--kw-verify-graph --kw-dispatch-gemm --kw-lower-to-rt --kw-lower-to-llvm \
		| mlir-translate --mlir-to-llvmir \
		> "$kw_root/ir_dumps/${base_name}.ll"
	echo "  [DUMP] ir_dumps/${base_name}.kw.mlir, ${base_name}.kw_rt.mlir, ${base_name}.ll"
done
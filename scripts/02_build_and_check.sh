#!/usr/bin/env bash
set -euo pipefail

kw_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" != --inside-clean-env ]]; then
    exec /bin/bash "$kw_root/scripts/01_env.sh" \
        /bin/bash "$kw_root/scripts/02_build_and_check.sh" --inside-clean-env
fi

cd "$kw_root"

echo "=== [1/4] Configure & Build MLIR Compiler (build/compiler) ==="
cmake -S "$kw_root" -B "$kw_root/build/compiler" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/usr/bin/gcc \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja \
    -DLLVM_DIR="$LLVM_DIR" -DMLIR_DIR="$MLIR_DIR" \
    -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build "$kw_root/build/compiler" --parallel 2

echo "=== [2/4] Run MLIR lit Tests (check-kw) ==="
cmake --build "$kw_root/build/compiler" --target check-kw

echo "=== [3/4] Configure & Build CUDA Runtime (build/runtime) ==="
cmake -S "$kw_root/runtime" -B "$kw_root/build/runtime" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
    -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja
cmake --build "$kw_root/build/runtime" --parallel 2

echo "=== [4/4] Run Standalone GPU Runtime Unit Test ==="
"$kw_root/build/runtime/test_cuda_rt"
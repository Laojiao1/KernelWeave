#!/usr/bin/env bash
set -euo pipefail

kw_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cmake_bin="/mnt/e/Code/C++Compiler/7_MLIR/.tools/cmake-3.28.6-linux-x86_64/bin"
test -x "$cmake_bin/cmake"
mkdir -p "$kw_root/build/tmp"

if [[ $# -eq 0 ]]; then
    printf 'KernelWeave clean shell (MLIR 18.1.8 + CUDA 12.8): %s\n' "$kw_root"
    set -- /bin/bash --noprofile --norc
fi

# 清空 Conda 及外部链接变量，锁定系统 GCC 9.4、LLVM 18.1.8 与 CUDA 12.8。
exec env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONPATH -u PYTHONHOME \
    -u CMAKE_PREFIX_PATH -u CMAKE_TOOLCHAIN_FILE -u BASH_ENV \
    -u CFLAGS -u CXXFLAGS -u LDFLAGS -u CPATH -u LIBRARY_PATH \
    -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u PKG_CONFIG_PATH \
    PATH="$cmake_bin:/usr/lib/llvm-18/bin:/usr/local/cuda/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
    CC=/usr/bin/gcc CXX=/usr/bin/g++ PYTHONNOUSERSITE=1 \
    LLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm \
    MLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir \
    TMPDIR="$kw_root/build/tmp" KW_ROOT="$kw_root" \
    "$@"
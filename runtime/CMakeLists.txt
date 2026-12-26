cmake_minimum_required(VERSION 3.20)
project(KernelWeaveRuntime LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 120)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)

set(KW_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")

add_library(kernelweave_cuda_rt SHARED
    "${KW_ROOT}/lib/Runtime/cuda_rt_api.cpp"
    "${KW_ROOT}/lib/Runtime/kernels/gemm_kernels.cu"
    "${KW_ROOT}/lib/Runtime/kernels/elemwise_kernels.cu"
    "${KW_ROOT}/lib/Runtime/kernels/softmax_kernels.cu"
    "${KW_ROOT}/lib/Runtime/kernels/transpose_kernels.cu"
)
target_include_directories(kernelweave_cuda_rt PUBLIC "${KW_ROOT}/include")
target_link_libraries(kernelweave_cuda_rt PRIVATE CUDA::cudart)

add_executable(test_cuda_rt "${KW_ROOT}/tests/runtime/test_cuda_rt.cpp")
target_include_directories(test_cuda_rt PRIVATE "${KW_ROOT}/include")
target_link_libraries(test_cuda_rt PRIVATE kernelweave_cuda_rt CUDA::cudart)

# 独立 AOT 加载执行器：故意不直接链接 kernelweave_cuda_rt，验证 dlopen(model.so) 动态拉起运行库
add_executable(kw-run "${KW_ROOT}/tools/kw-run/kw-run.cpp")
target_include_directories(kw-run PRIVATE "${KW_ROOT}/include")
target_link_libraries(kw-run PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})

# 端到端 AOT 回归测试：调用 kwc.py + 全新 kw-run 进程并与 CPU double 参考对拍
add_executable(test_v1_e2e "${KW_ROOT}/tests/e2e/test_v1_e2e.cpp")
target_compile_definitions(test_v1_e2e PRIVATE KW_ROOT_DIR="${KW_ROOT}")

# FP16 端到端 AOT 回归测试（含 NK vs KN 对照与末层 Cast / 恒等返回验证）
add_executable(test_v2_fp16_e2e "${KW_ROOT}/tests/e2e/test_v2_fp16_e2e.cpp")
target_link_libraries(test_v2_fp16_e2e PRIVATE CUDA::cudart)
target_compile_definitions(test_v2_fp16_e2e PRIVATE KW_ROOT_DIR="${KW_ROOT}")
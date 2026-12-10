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
)
target_include_directories(kernelweave_cuda_rt PUBLIC "${KW_ROOT}/include")
target_link_libraries(kernelweave_cuda_rt PRIVATE CUDA::cudart)

add_executable(test_cuda_rt "${KW_ROOT}/tests/runtime/test_cuda_rt.cpp")
target_include_directories(test_cuda_rt PRIVATE "${KW_ROOT}/include")
target_link_libraries(test_cuda_rt PRIVATE kernelweave_cuda_rt CUDA::cudart)
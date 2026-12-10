#ifndef KERNELWEAVE_RUNTIME_KERNELS_H
#define KERNELWEAVE_RUNTIME_KERNELS_H

#include <cuda_runtime.h>
#include <cstdint>

#include "KernelWeave/Common/ABI.h"

namespace kw::runtime {

// V1 先接通 FP32 tiled GEMM（支持 transpose_b=false/true），V2 在此处无缝接入 FP16 WMMA。
cudaError_t launch_gemm_fp32(const float* a, const float* b, float* c,
                                int M, int N, int K, bool transpose_b,
                                cudaStream_t stream);

cudaError_t launch_bias_add_fp32(const float* input, const float* bias, float* output,
                                int M, int N, cudaStream_t stream);

cudaError_t launch_relu_fp32(const float* input, float* output,
                                int64_t total_elems, cudaStream_t stream);

}  // namespace kw::runtime

#endif  // KERNELWEAVE_RUNTIME_KERNELS_H
#ifndef KERNELWEAVE_RUNTIME_KERNELS_H
#define KERNELWEAVE_RUNTIME_KERNELS_H

#include <cuda_runtime.h>
#include <cstdint>

#include "KernelWeave/Common/ABI.h"

namespace kw::runtime {

cudaError_t launch_gemm_fp32(const float* a, const float* b, float* c,
    int M, int N, int K, bool transpose_b,
    cudaStream_t stream);

cudaError_t launch_gemm_fp16(const void* a, const void* b, float* c,
	int M, int N, int K, bool transpose_b,
	KwGemmCandidate candidate, cudaStream_t stream);

cudaError_t launch_bias_add_fp32(const float* input, const float* bias, float* output,
    int M, int N, cudaStream_t stream);

cudaError_t launch_relu_fp32(const float* input, float* output,
    int64_t total_elems, cudaStream_t stream);

cudaError_t launch_cast(const void* input, void* output,
    KwDType src_dtype, KwDType dst_dtype,
    int64_t total_elems, cudaStream_t stream);

cudaError_t launch_bias_relu_fp32(const float* input, const float* bias, float* output, 
    int M, int N, cudaStream_t stream);

cudaError_t launch_silu_fp32(const float* input, float* output,
	int64_t total_elems, cudaStream_t stream);

cudaError_t launch_mul_fp32(const float* lhs, const float* rhs, float* output,
	int64_t total_elems, cudaStream_t stream);

cudaError_t launch_add_fp32(const float* lhs, const float* rhs, float* output,
	int64_t total_elems, cudaStream_t stream);

cudaError_t launch_silu_mul_fp32(const float* gate, const float* up, float* output,
	int64_t total_elems, cudaStream_t stream);

cudaError_t launch_softmax(const void* input, void* output,
	KwDType dtype, int M, int N, cudaStream_t stream);

cudaError_t launch_bias_relu_cast_f32_to_f16(const float* input, const float* bias,
	void* output, int M, int N, cudaStream_t stream);

cudaError_t launch_transpose(const void* input, void* output, KwDType dtype, int rank,
	const int64_t* in_sizes, const int64_t* out_sizes,
	const int32_t* perm, cudaStream_t stream);

cudaError_t launch_silu_fp16(const void* input, void* output,
	int64_t total_elems, cudaStream_t stream);

cudaError_t launch_mul_fp16(const void* lhs, const void* rhs, void* output,
	int64_t total_elems, cudaStream_t stream);

cudaError_t launch_add_fp16(const void* lhs, const void* rhs, void* output,
	int64_t total_elems, cudaStream_t stream);

cudaError_t launch_silu_mul_fp16(const void* gate, const void* up, void* output,
	int64_t total_elems, cudaStream_t stream);

}  // namespace kw::runtime

#endif  // KERNELWEAVE_RUNTIME_KERNELS_H
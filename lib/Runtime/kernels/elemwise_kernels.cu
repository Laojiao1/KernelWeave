#include "kernels.h"
#include <cuda_fp16.h>
#include <cmath>

namespace kw::runtime {
namespace {

constexpr int kThreads = 256;

__global__ void bias_add_fp32_kernel(const float* __restrict__ input, const float* __restrict__ bias,
    float* __restrict__ output, int M, int N) {
    const int64_t total = static_cast<int64_t>(M) * N;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        // 2D 行主序下按列广播：列号 col = idx % N。
        const int col = static_cast<int>(idx % N);
        output[idx] = input[idx] + bias[col];
    }
}

__global__ void relu_fp32_kernel(const float* __restrict__ input, float* __restrict__ output,
    int64_t total_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        const float v = input[idx];
        output[idx] = v > 0.0f ? v : 0.0f;
    }
}

__global__ void cast_f32_to_f16_kernel(const float* __restrict__ input, half* __restrict__ output, 
    int64_t total_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total_elems) {
		output[idx] = __float2half(input[idx]);
	}
}

__global__ void cast_f16_to_f32_kernel(const half* __restrict__ input, float* __restrict__ output,
	int64_t total_elems) {
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total_elems) {
		output[idx] = __half2float(input[idx]);
	}
}

__global__ void bias_relu_fp32_kernel(const float* __restrict__ input, const float* __restrict__ bias,
    float* __restrict__ output, int M, int N) {
	const int64_t total = static_cast<int64_t>(M) * N;
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total) {
		// 沿用 bias_add + relu 的计算表达式，保证正常有限输入下融合前后逐位一致，同时将中间结果 v 留在线程寄存器内，省一次全局显存读写
		const int col = static_cast<int>(idx % N);
		const float v = input[idx] + bias[col];
		output[idx] = v > 0.0f ? v : 0.0f;
	}
}

__global__ void bias_relu_cast_f32_to_f16_kernel(const float* __restrict__ input,
	const float* __restrict__ bias, half* __restrict__ output, int M, int N) {
	const int64_t total = static_cast<int64_t>(M) * N;
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total) {
		// 严格沿用 bias_relu_fp32_kernel + cast_f32_to_f16_kernel 的表达式，保证有限输入下逐位一致。
		// 中间 FP32 结果 v 留在线程寄存器内，直接缩窄为 half 写出，省掉一整块 FP32 全局显存读写。
		const int col = static_cast<int>(idx % N);
		const float v = input[idx] + bias[col];
		output[idx] = __float2half(v > 0.0f ? v : 0.0f);
	}
}

// 与未融合 silu 共用同一计算表达式，确保融合内核 silu_mul 在有限输入下逐位一致。
__device__ __forceinline__ float silu_eval(float x) {
	return x / (1.0f + expf(-x));
}

__global__ void silu_fp32_kernel(const float* __restrict__ input, float* __restrict__ output,
	int64_t total_elems) {
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total_elems) {
		output[idx] = silu_eval(input[idx]);
	}
}

__global__ void mul_fp32_kernel(const float* __restrict__ lhs, const float* __restrict__ rhs,
	float* __restrict__ output, int64_t total_elems) {
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total_elems) {
		output[idx] = lhs[idx] * rhs[idx];
	}
}

__global__ void add_fp32_kernel(const float* __restrict__ lhs, const float* __restrict__ rhs,
	float* __restrict__ output, int64_t total_elems) {
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total_elems) {
		output[idx] = lhs[idx] + rhs[idx];
	}
}

__global__ void silu_mul_fp32_kernel(const float* __restrict__ gate, const float* __restrict__ up,
	float* __restrict__ output, int64_t total_elems) {
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total_elems) {
		// 中间结果 silu(gate) 留在线程寄存器内，省去一次全局显存写回与再读取。
		output[idx] = silu_eval(gate[idx]) * up[idx];
	}
}

__global__ void silu_fp16_kernel(const half* __restrict__ input, half* __restrict__ output,
	int64_t total_elems) {
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total_elems) {
		output[idx] = __float2half_rn(silu_eval(__half2float(input[idx])));
	}
}

__global__ void mul_fp16_kernel(const half* __restrict__ lhs, const half* __restrict__ rhs,
	half* __restrict__ output, int64_t total_elems) {
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total_elems) {
		output[idx] = __float2half_rn(__half2float(lhs[idx]) * __half2float(rhs[idx]));
	}
}

__global__ void add_fp16_kernel(const half* __restrict__ lhs, const half* __restrict__ rhs,
	half* __restrict__ output, int64_t total_elems) {
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total_elems) {
		output[idx] = __float2half_rn(__half2float(lhs[idx]) + __half2float(rhs[idx]));
	}
}

__global__ void silu_mul_fp16_kernel(const half* __restrict__ gate, const half* __restrict__ up,
	half* __restrict__ output, int64_t total_elems) {
	const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx < total_elems) {
		// 在寄存器内保留未融合 FP16 silu 的 __float2half_rn 中间舍入边界，
		// 省去全局显存往返同时保证融合前后逐比特一致（gate=1.0, up=2.5 -> 1.8271484375）。
		const half s_h = __float2half_rn(silu_eval(__half2float(gate[idx])));
		output[idx] = __float2half_rn(__half2float(s_h) * __half2float(up[idx]));
	}
}

}  // namespace

cudaError_t launch_bias_add_fp32(const float* input, const float* bias, float* output,
                                 int M, int N, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(M) * N;
    if (total == 0) return cudaSuccess;
    const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
    bias_add_fp32_kernel<<<blocks, kThreads, 0, stream>>>(input, bias, output, M, N);
    return cudaGetLastError();
}

cudaError_t launch_relu_fp32(const float* input, float* output,
                             int64_t total_elems, cudaStream_t stream) {
    if (total_elems == 0) return cudaSuccess;
    const int blocks = static_cast<int>((total_elems + kThreads - 1) / kThreads);
    relu_fp32_kernel<<<blocks, kThreads, 0, stream>>>(input, output, total_elems);
    return cudaGetLastError();
}

cudaError_t launch_cast(const void* input, void* output, KwDType src_dtype, KwDType dst_dtype,
	int64_t total_elems, cudaStream_t stream) {
	if (total_elems == 0) return cudaSuccess;
	if (src_dtype == dst_dtype) {
		const size_t elem_bytes = (src_dtype == KW_F16) ? 2 : 4;
		return cudaMemcpyAsync(output, input, static_cast<size_t>(total_elems) * elem_bytes,
			cudaMemcpyDeviceToDevice, stream);
	}
	const int blocks = static_cast<int>((total_elems + kThreads - 1) / kThreads);
	if (src_dtype == KW_F32 && dst_dtype == KW_F16) {
		cast_f32_to_f16_kernel<<<blocks, kThreads, 0, stream>>>(
			static_cast<const float*>(input), static_cast<half*>(output), total_elems);
		return cudaGetLastError();
	}
	if (src_dtype == KW_F16 && dst_dtype == KW_F32) {
		cast_f16_to_f32_kernel<<<blocks, kThreads, 0, stream>>>(
			static_cast<const half*>(input), static_cast<float*>(output), total_elems);
		return cudaGetLastError();
	}
	return cudaErrorInvalidValue;
}

cudaError_t launch_bias_relu_fp32(const float* input, const float* bias, float* output, 
    int M, int N, cudaStream_t stream) {
        const int64_t total = static_cast<int64_t>(M) * N;
        if (total == 0) return cudaSuccess;
        const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
        bias_relu_fp32_kernel<<<blocks, kThreads, 0, stream>>>(input, bias, output, M, N);
        return cudaGetLastError();
}

cudaError_t launch_bias_relu_cast_f32_to_f16(const float* input, const float* bias,
	void* output, int M, int N, cudaStream_t stream) {
	const int64_t total = static_cast<int64_t>(M) * N;
	if (total == 0)
		return cudaSuccess;
	const int blocks = static_cast<int>((total + kThreads - 1) / kThreads);
	bias_relu_cast_f32_to_f16_kernel<<<blocks, kThreads, 0, stream>>>(
		input, bias, static_cast<half*>(output), M, N);
	return cudaGetLastError();
}

cudaError_t launch_silu_fp32(const float* input, float* output,
	int64_t total_elems, cudaStream_t stream) {
	if (total_elems == 0) return cudaSuccess;
	const int blocks = static_cast<int>((total_elems + kThreads - 1) / kThreads);
	silu_fp32_kernel<<<blocks, kThreads, 0, stream>>>(input, output, total_elems);
	return cudaGetLastError();
}

cudaError_t launch_mul_fp32(const float* lhs, const float* rhs, float* output,
	int64_t total_elems, cudaStream_t stream) {
	if (total_elems == 0) return cudaSuccess;
	const int blocks = static_cast<int>((total_elems + kThreads - 1) / kThreads);
	mul_fp32_kernel<<<blocks, kThreads, 0, stream>>>(lhs, rhs, output, total_elems);
	return cudaGetLastError();
}

cudaError_t launch_add_fp32(const float* lhs, const float* rhs, float* output,
	int64_t total_elems, cudaStream_t stream) {
	if (total_elems == 0) return cudaSuccess;
	const int blocks = static_cast<int>((total_elems + kThreads - 1) / kThreads);
	add_fp32_kernel<<<blocks, kThreads, 0, stream>>>(lhs, rhs, output, total_elems);
	return cudaGetLastError();
}

cudaError_t launch_silu_mul_fp32(const float* gate, const float* up, float* output,
	int64_t total_elems, cudaStream_t stream) {
	if (total_elems == 0) return cudaSuccess;
	const int blocks = static_cast<int>((total_elems + kThreads - 1) / kThreads);
	silu_mul_fp32_kernel<<<blocks, kThreads, 0, stream>>>(gate, up, output, total_elems);
	return cudaGetLastError();
}

cudaError_t launch_silu_fp16(const void* input, void* output,
	int64_t total_elems, cudaStream_t stream) {
	if (total_elems == 0) return cudaSuccess;
	const int blocks = static_cast<int>((total_elems + kThreads - 1) / kThreads);
	silu_fp16_kernel<<<blocks, kThreads, 0, stream>>>(
		static_cast<const half*>(input), static_cast<half*>(output), total_elems);
	return cudaGetLastError();
}

cudaError_t launch_mul_fp16(const void* lhs, const void* rhs, void* output,
	int64_t total_elems, cudaStream_t stream) {
	if (total_elems == 0) return cudaSuccess;
	const int blocks = static_cast<int>((total_elems + kThreads - 1) / kThreads);
	mul_fp16_kernel<<<blocks, kThreads, 0, stream>>>(
		static_cast<const half*>(lhs), static_cast<const half*>(rhs),
		static_cast<half*>(output), total_elems);
	return cudaGetLastError();
}

cudaError_t launch_add_fp16(const void* lhs, const void* rhs, void* output,
	int64_t total_elems, cudaStream_t stream) {
	if (total_elems == 0) return cudaSuccess;
	const int blocks = static_cast<int>((total_elems + kThreads - 1) / kThreads);
	add_fp16_kernel<<<blocks, kThreads, 0, stream>>>(
		static_cast<const half*>(lhs), static_cast<const half*>(rhs),
		static_cast<half*>(output), total_elems);
	return cudaGetLastError();
}

cudaError_t launch_silu_mul_fp16(const void* gate, const void* up, void* output,
	int64_t total_elems, cudaStream_t stream) {
	if (total_elems == 0) return cudaSuccess;
	const int blocks = static_cast<int>((total_elems + kThreads - 1) / kThreads);
	silu_mul_fp16_kernel<<<blocks, kThreads, 0, stream>>>(
		static_cast<const half*>(gate), static_cast<const half*>(up),
		static_cast<half*>(output), total_elems);
	return cudaGetLastError();
}

}  // namespace kw::runtime
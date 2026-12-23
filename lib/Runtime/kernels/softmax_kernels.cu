#include "kernels.h"

#include <cuda_fp16.h>

#include <cfloat>
#include <cstdint>

namespace kw::runtime {
namespace {

constexpr int kThreads = 256;

// 脱离 ATen/c10 后显式处理 float / half 转换，保证规约与指数运算始终在 FP32 中完成。
__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(half v) { return __half2float(v); }

template <typename scalar_t>
__device__ __forceinline__ scalar_t from_float(float v);

template <>
__device__ __forceinline__ float from_float<float>(float v) { return v; }

template <>
__device__ __forceinline__ half from_float<half>(float v) { return __float2half(v); }

// 通用行 Softmax（1 个 Block 负责 1 行）：覆盖 FP16、小列数及非 16B 对齐场景。
template <typename scalar_t>
__global__ void softmax_block_kernel(const scalar_t* __restrict__ input,
	scalar_t* __restrict__ output, int M, int N) {
	extern __shared__ float sdata[];

	const int row = blockIdx.x;
	const int tid = threadIdx.x;
	const int block_size = blockDim.x;
	if (row >= M) return;

	// 使用 size_t 计算行偏移，避免大矩阵下 row * N 的 int32 溢出。
	const size_t row_offset = static_cast<size_t>(row) * static_cast<size_t>(N);
	const scalar_t* row_input = input + row_offset;
	scalar_t* row_output = output + row_offset;

	// 第 1 趟读取：求行最大值 row_max（防止后续 expf 上溢成 inf/NaN）。
	float thread_max = -FLT_MAX;
	for (int col = tid; col < N; col += block_size) {
		thread_max = fmaxf(thread_max, to_float(row_input[col]));
	}
	sdata[tid] = thread_max;
	__syncthreads();

	for (int stride = block_size / 2; stride > 0; stride >>= 1) {
		if (tid < stride) {
			sdata[tid] = fmaxf(sdata[tid], sdata[tid + stride]);
		}
		__syncthreads();
	}
	const float row_max = sdata[0];
	// 等待全 Block 线程把 row_max 读入各自寄存器，防止线程 0 在其他 Warp 读完前覆写 sdata[0] 引发 WAR 竞争。
	__syncthreads();

	// 第 2 趟读取：FP32 累加 exp(x - row_max) 求行和。
	float thread_sum = 0.0f;
	for (int col = tid; col < N; col += block_size) {
		thread_sum += expf(to_float(row_input[col]) - row_max);
	}
	sdata[tid] = thread_sum;
	__syncthreads();

	for (int stride = block_size / 2; stride > 0; stride >>= 1) {
		if (tid < stride) {
			sdata[tid] += sdata[tid + stride];
		}
		__syncthreads();
	}
	const float inv_sum = 1.0f / sdata[0];

	// 第 3 趟读取并写回：归一化结果转换回目标精度。
	for (int col = tid; col < N; col += block_size) {
		const float p = expf(to_float(row_input[col]) - row_max) * inv_sum;
		row_output[col] = from_float<scalar_t>(p);
	}
}

// Online Softmax 的流式规约状态 (局部最大值 m, 局部指数和 d)。
struct MDState {
	float m;
	float d;
};

__device__ __forceinline__ MDState combine_md(MDState a, MDState b) {
	// 显式处理空状态（d == 0），避免 -FLT_MAX 参与 expf 差值时触发边界异常。
	if (a.d == 0.0f) return b;
	if (b.d == 0.0f) return a;
	if (a.m < b.m) {
		return {b.m, a.d * expf(a.m - b.m) + b.d};
	}
	return {a.m, b.d * expf(b.m - a.m) + a.d};
}

__device__ __forceinline__ MDState warp_reduce_md(MDState state) {
	#pragma unroll
	for (int mask = 16; mask > 0; mask >>= 1) {
		MDState other;
		other.m = __shfl_down_sync(0xffffffff, state.m, mask);
		other.d = __shfl_down_sync(0xffffffff, state.d, mask);
		state = combine_md(state, other);
	}
	return state;
}

__device__ __forceinline__ MDState block_reduce_md(MDState state, MDState* s_mem) {
	const int lane_id = threadIdx.x & 31;
	const int warp_id = threadIdx.x >> 5;

	state = warp_reduce_md(state);
	if (lane_id == 0) {
		s_mem[warp_id] = state;
	}
	__syncthreads();

	const int num_warps = blockDim.x >> 5;
	MDState block_state = (threadIdx.x < num_warps) ? s_mem[lane_id] : MDState{-FLT_MAX, 0.0f};
	if (warp_id == 0) {
		block_state = warp_reduce_md(block_state);
	}
	if (threadIdx.x == 0) {
		s_mem[0] = block_state;
	}
	__syncthreads();
	return s_mem[0];
}

// FP32 float4 向量化 Online Softmax：单趟融合 max/sum 规约，整体从 3 趟降为 2 趟全局显存读入。
__global__ void softmax_online_kernel(const float* __restrict__ input,
	float* __restrict__ output, int M, int N) {
	extern __shared__ MDState s_mem_md[];

	const int row = blockIdx.x;
	const int tid = threadIdx.x;
	const int block_size = blockDim.x;
	if (row >= M) return;

	const size_t row_offset = static_cast<size_t>(row) * static_cast<size_t>(N);
	const float* row_input = input + row_offset;
	float* row_output = output + row_offset;

	const int num_vec = N / 4;
	const int tail_start = num_vec * 4;

	// 第 1 趟读取：float4 矢量化流式更新 (m, d)，把 max 与 sum 合并进同一遍遍历。
	MDState thread_md = {-FLT_MAX, 0.0f};
	const float4* vec_input = reinterpret_cast<const float4*>(row_input);
	for (int idx = tid; idx < num_vec; idx += block_size) {
		const float4 val4 = vec_input[idx];
		thread_md = combine_md(thread_md, {val4.x, 1.0f});
		thread_md = combine_md(thread_md, {val4.y, 1.0f});
		thread_md = combine_md(thread_md, {val4.z, 1.0f});
		thread_md = combine_md(thread_md, {val4.w, 1.0f});
	}
	for (int col = tail_start + tid; col < N; col += block_size) {
		thread_md = combine_md(thread_md, {row_input[col], 1.0f});
	}

	const MDState row_md = block_reduce_md(thread_md, s_mem_md);
	const float row_max = row_md.m;
	const float inv_sum = 1.0f / row_md.d;

	// 第 2 趟读取并写回：用全局 (row_max, inv_sum) 完成归一化输出。
	float4* vec_output = reinterpret_cast<float4*>(row_output);
	for (int idx = tid; idx < num_vec; idx += block_size) {
		const float4 val4 = vec_input[idx];
		float4 out4;
		out4.x = expf(val4.x - row_max) * inv_sum;
		out4.y = expf(val4.y - row_max) * inv_sum;
		out4.z = expf(val4.z - row_max) * inv_sum;
		out4.w = expf(val4.w - row_max) * inv_sum;
		vec_output[idx] = out4;
	}
	for (int col = tail_start + tid; col < N; col += block_size) {
		row_output[col] = expf(row_input[col] - row_max) * inv_sum;
	}
}

}  // namespace

cudaError_t launch_softmax(const void* input, void* output,
	KwDType dtype, int M, int N, cudaStream_t stream) {
	if (M == 0 || N == 0) return cudaSuccess;

	// 只有 FP32、列数 >= 1024 且整除 4（保证每行起址对齐）、首地址 16B 对齐时才进入 float4 Online 快路径。
	bool use_online = false;
	if (dtype == KW_F32 && N >= 1024 && (N % 4 == 0)) {
		const uintptr_t in_addr = reinterpret_cast<uintptr_t>(input);
		const uintptr_t out_addr = reinterpret_cast<uintptr_t>(output);
		use_online = (in_addr % alignof(float4) == 0) && (out_addr % alignof(float4) == 0);
	}

	if (use_online) {
		// 仅需存放 8 个 Warp 的 MDState（64 字节 Shared Memory），远小于通用 Block 版（1024 字节）。
		const size_t smem_bytes = (kThreads / 32) * sizeof(MDState);
		softmax_online_kernel<<<M, kThreads, smem_bytes, stream>>>(
			static_cast<const float*>(input), static_cast<float*>(output), M, N);
		return cudaGetLastError();
	}

	const size_t smem_bytes = kThreads * sizeof(float);
	if (dtype == KW_F32) {
		softmax_block_kernel<float><<<M, kThreads, smem_bytes, stream>>>(
			static_cast<const float*>(input), static_cast<float*>(output), M, N);
		return cudaGetLastError();
	}
	if (dtype == KW_F16) {
		softmax_block_kernel<half><<<M, kThreads, smem_bytes, stream>>>(
			static_cast<const half*>(input), static_cast<half*>(output), M, N);
		return cudaGetLastError();
	}
	return cudaErrorInvalidValue;
}

}  // namespace kw::runtime
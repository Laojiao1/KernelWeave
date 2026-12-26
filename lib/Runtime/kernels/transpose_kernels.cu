#include "kernels.h"

#include <algorithm>
#include <cstdint>

namespace kw::runtime {
namespace {

constexpr int kThreads = 256;

// 按值传入 GPU 核参数空间（零设备端额外分配，天然兼容 CUDA Graph）。
struct TransposeParams {
	int32_t rank;
	int64_t out_sizes[4];
	int64_t in_strides_for_out_dim[4];
};

// 通用 2D～4D 连续转置核：以输出线性下标驱动线程，保证写端 100% 合并访存。
// 针对 Transformer 最常见的 4D perm=[0, 2, 1, 3]，末维 D 不变且步长为 1，读端同样连续合并。
template <typename T>
__global__ void transpose_generic_kernel(const T* __restrict__ input,
	T* __restrict__ output, int64_t total_elems, TransposeParams params) {
	const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
	for (int64_t out_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		out_idx < total_elems;
		out_idx += stride) {
		int64_t rem = out_idx;
		int64_t in_idx = 0;
		for (int d = params.rank - 1; d >= 0; --d) {
			const int64_t dim = params.out_sizes[d];
			const int64_t coord = rem % dim;
			rem /= dim;
			in_idx += coord * params.in_strides_for_out_dim[d];
		}
		output[out_idx] = input[in_idx];
	}
}

}  // namespace

cudaError_t launch_transpose(const void* input, void* output,
	KwDType dtype, int rank,
	const int64_t* in_sizes, const int64_t* out_sizes,
	const int32_t* perm, cudaStream_t stream) {
	int64_t total_elems = 1;
	bool is_identity = true;
	int64_t in_strides[4] = {1, 1, 1, 1};
	for (int d = rank - 1; d >= 0; --d) {
		total_elems *= out_sizes[d];
		if (perm[d] != d)
			is_identity = false;
	}
	if (total_elems == 0)
		return cudaSuccess;

	// 恒等置换直接走异步 D2D 拷贝，避免无意义的下标取模开销。
	if (is_identity) {
		const size_t elem_bytes = (dtype == KW_F16) ? sizeof(uint16_t) : sizeof(float);
		return cudaMemcpyAsync(output, input,
			static_cast<size_t>(total_elems) * elem_bytes,
			cudaMemcpyDeviceToDevice, stream);
	}

	int64_t running = 1;
	for (int d = rank - 1; d >= 0; --d) {
		in_strides[d] = running;
		running *= in_sizes[d];
	}

	TransposeParams params{};
	params.rank = rank;
	for (int d = 0; d < rank; ++d) {
		params.out_sizes[d] = out_sizes[d];
		// 提前按输出维度重排输入步长，核函数内无需再查 perm 数组。
		params.in_strides_for_out_dim[d] = in_strides[perm[d]];
	}

	const int blocks = static_cast<int>(
		std::min<int64_t>((total_elems + kThreads - 1) / kThreads, 65535));
	if (dtype == KW_F32) {
		transpose_generic_kernel<float><<<blocks, kThreads, 0, stream>>>(
			static_cast<const float*>(input), static_cast<float*>(output),
			total_elems, params);
		return cudaGetLastError();
	}
	if (dtype == KW_F16) {
		// 用 uint16_t 逐比特搬运 FP16，保留 -0.0 与次正规数，确保与 PyTorch 字节级一致。
		transpose_generic_kernel<uint16_t><<<blocks, kThreads, 0, stream>>>(
			static_cast<const uint16_t*>(input), static_cast<uint16_t*>(output),
			total_elems, params);
		return cudaGetLastError();
	}
	return cudaErrorInvalidValue;
}

}  // namespace kw::runtime
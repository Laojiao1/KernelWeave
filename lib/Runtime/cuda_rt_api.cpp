#include "KernelWeave/Common/ABI.h"
#include "KernelWeave/Common/GemmDispatchPolicy.h"
#include "kernels/kernels.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <limits>


namespace {

// 校验张量描述符是否为行主序连续存储，避免把非连续视图静默当连续内存算错。
bool is_contiguous(const KwTensorDesc* t) {
    if (!t || !t->data || t->rank < 1 || t->rank > 4) return false;
    int64_t expected_stride = 1;
    for (int i = t->rank - 1; i >= 0; --i) {
        if (t->sizes[i] <= 0) return false;
        if (t->strides[i] != expected_stride) return false;
        expected_stride *= t->sizes[i];
    }
    return true;
}

int32_t check_cuda(cudaError_t err, const char* op_name) {
    if (err == cudaSuccess) return KW_OK;
    std::fprintf(stderr, "[KernelWeave RT] %s failed: %s\n", op_name, cudaGetErrorString(err));
    return KW_ERR_CUDA;
}

int32_t validate_same_shape_elemwise_unary(const KwTensorDesc* input, const KwTensorDesc* output,
	int64_t& total) {
	if (!is_contiguous(input) || !is_contiguous(output)) return KW_ERR_INVALID_ARG;
	if (input->rank != output->rank) return KW_ERR_INVALID_ARG;
	total = 1;
	for (int i = 0; i < input->rank; ++i) {
		if (input->sizes[i] != output->sizes[i]) return KW_ERR_INVALID_ARG;
		total *= input->sizes[i];
	}
	const bool dtype_ok = (input->dtype == KW_F32 || input->dtype == KW_F16);
	if (!dtype_ok || output->dtype != input->dtype) return KW_ERR_UNSUPPORTED;
	return KW_OK;
}

int32_t validate_same_shape_elemwise_binary(const KwTensorDesc* lhs, const KwTensorDesc* rhs,
	const KwTensorDesc* output, int64_t& total) {
	if (!is_contiguous(lhs) || !is_contiguous(rhs) || !is_contiguous(output)) {
		return KW_ERR_INVALID_ARG;
	}
	if (lhs->rank != rhs->rank || lhs->rank != output->rank) return KW_ERR_INVALID_ARG;
	total = 1;
	for (int i = 0; i < lhs->rank; ++i) {
		if (lhs->sizes[i] != rhs->sizes[i] || lhs->sizes[i] != output->sizes[i]) {
			return KW_ERR_INVALID_ARG;
		}
		total *= lhs->sizes[i];
	}
	const bool dtype_ok = (lhs->dtype == KW_F32 || lhs->dtype == KW_F16);
	if (!dtype_ok || rhs->dtype != lhs->dtype || output->dtype != lhs->dtype) {
		return KW_ERR_UNSUPPORTED;
	}
	return KW_OK;
}

}  // namespace

extern "C" {

int32_t kw_rt_alloc(int64_t nbytes, void* stream, void** out_ptr) {
    if (!out_ptr || nbytes < 0) return KW_ERR_INVALID_ARG;
    if (nbytes == 0) {
        *out_ptr = nullptr;
        return KW_OK;
    }
    return check_cuda(
        cudaMallocAsync(out_ptr, static_cast<size_t>(nbytes), static_cast<cudaStream_t>(stream)),
        "cudaMallocAsync");
}

int32_t kw_rt_free(void* ptr, void* stream) {
    if (!ptr) return KW_OK;
    return check_cuda(cudaFreeAsync(ptr, static_cast<cudaStream_t>(stream)), "cudaFreeAsync");
}

int32_t kw_rt_lookup_weight(const KwWeightTable* table, const char* name, void** out_ptr) {
    if (!table || !name || !out_ptr) return KW_ERR_INVALID_ARG;
    for (int32_t i = 0; i < table->count; ++i) {
        // 按照权重名匹配，找到后把对应的设备指针写回
        if (table->entries[i].name && std::strcmp(table->entries[i].name, name) == 0) {
            *out_ptr = table->entries[i].desc.data;
            return KW_OK;
        }
    }
    std::fprintf(stderr, "[KernelWeave RT] weight not found: %s\n", name);
    return KW_ERR_WEIGHT_NOT_FOUND;
}

int32_t kw_rt_gemm(const KwTensorDesc* a, const KwTensorDesc* b, const KwTensorDesc* c,
                   int32_t transpose_b, int32_t candidate, void* stream) {
    if (!is_contiguous(a) || !is_contiguous(b) || !is_contiguous(c)) return KW_ERR_INVALID_ARG;
    if (a->rank != 2 || b->rank != 2 || c->rank != 2) return KW_ERR_INVALID_ARG;

    const int64_t M = a->sizes[0];
    const int64_t K = a->sizes[1];
    const int64_t N = transpose_b ? b->sizes[0] : b->sizes[1];
    const int64_t b_K = transpose_b ? b->sizes[1] : b->sizes[0];
    if (b_K != K || c->sizes[0] != M || c->sizes[1] != N) return KW_ERR_INVALID_ARG;

    const auto input_dtype = static_cast<KwDType>(a->dtype);
    if (b->dtype != a->dtype || c->dtype != KW_F32) return KW_ERR_UNSUPPORTED;

    // 仅当调用方传 AUTO 时由 Runtime 按默认共享策略选择；显式候选采用编译期性能决策
	KwGemmCandidate selected = static_cast<KwGemmCandidate>(candidate);
	if (selected == KW_GEMM_AUTO) {
		selected = kw::selectGemmCandidate(input_dtype, transpose_b != 0, M, N, K);
	}

	if (input_dtype == KW_F32 && selected == KW_GEMM_TILED) {
		return check_cuda(
			kw::runtime::launch_gemm_fp32(
				static_cast<const float*>(a->data),
				static_cast<const float*>(b->data),
				static_cast<float*>(c->data),
				static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
				transpose_b != 0, static_cast<cudaStream_t>(stream)),
			"launch_gemm_fp32");
	}

	if (input_dtype == KW_F16) {
		return check_cuda(
			kw::runtime::launch_gemm_fp16(
				a->data, b->data,
				static_cast<float*>(c->data),
				static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
				transpose_b != 0, selected, static_cast<cudaStream_t>(stream)),
			"launch_gemm_fp16");
	}

	std::fprintf(stderr, "[KernelWeave RT] unsupported gemm dtype=%d candidate=%s\n",
		a->dtype, kw::gemmCandidateName(selected));
	return KW_ERR_UNSUPPORTED;
}

int32_t kw_rt_bias_add(const KwTensorDesc* input, const KwTensorDesc* bias,
                       const KwTensorDesc* output, void* stream) {
    if (!is_contiguous(input) || !is_contiguous(bias) || !is_contiguous(output)) {
        return KW_ERR_INVALID_ARG;
    }
    if (input->rank != 2 || bias->rank != 1 || output->rank != 2) return KW_ERR_INVALID_ARG;
    if (input->sizes[0] != output->sizes[0] || input->sizes[1] != output->sizes[1] ||
        bias->sizes[0] != input->sizes[1]) {
        return KW_ERR_INVALID_ARG;
    }
    if (input->dtype != KW_F32 || bias->dtype != KW_F32 || output->dtype != KW_F32) {
        return KW_ERR_UNSUPPORTED;
    }

    return check_cuda(
        kw::runtime::launch_bias_add_fp32(
            static_cast<const float*>(input->data),
            static_cast<const float*>(bias->data),
            static_cast<float*>(output->data),
            static_cast<int>(input->sizes[0]), static_cast<int>(input->sizes[1]),
            static_cast<cudaStream_t>(stream)),
        "launch_bias_add_fp32");
}

int32_t kw_rt_relu(const KwTensorDesc* input, const KwTensorDesc* output, void* stream) {
    if (!is_contiguous(input) || !is_contiguous(output)) return KW_ERR_INVALID_ARG;
    if (input->rank != output->rank) return KW_ERR_INVALID_ARG;
    int64_t total = 1;
    for (int i = 0; i < input->rank; ++i) {
        if (input->sizes[i] != output->sizes[i]) return KW_ERR_INVALID_ARG;
        total *= input->sizes[i];
    }
    if (input->dtype != KW_F32 || output->dtype != KW_F32) return KW_ERR_UNSUPPORTED;

    return check_cuda(
        kw::runtime::launch_relu_fp32(
            static_cast<const float*>(input->data),
            static_cast<float*>(output->data),
            total, static_cast<cudaStream_t>(stream)),
        "launch_relu_fp32");
}

int32_t kw_rt_cast(const KwTensorDesc* input, const KwTensorDesc* output, void* stream) {
	if (!is_contiguous(input) || !is_contiguous(output))
		return KW_ERR_INVALID_ARG;
	if (input->rank != output->rank)
		return KW_ERR_INVALID_ARG;
	int64_t total = 1;
	for (int i = 0; i < input->rank; ++i) {
		if (input->sizes[i] != output->sizes[i])
			return KW_ERR_INVALID_ARG;
		total *= input->sizes[i];
	}
	const bool src_ok = (input->dtype == KW_F32 || input->dtype == KW_F16);
	const bool dst_ok = (output->dtype == KW_F32 || output->dtype == KW_F16);
	if (!src_ok || !dst_ok)
		return KW_ERR_UNSUPPORTED;

	return check_cuda(
		kw::runtime::launch_cast(
			input->data, output->data,
			static_cast<KwDType>(input->dtype),
			static_cast<KwDType>(output->dtype),
			total, static_cast<cudaStream_t>(stream)),
		"launch_cast");
}

int32_t kw_rt_bias_relu(const KwTensorDesc* input, const KwTensorDesc* bias, const KwTensorDesc* output, void* stream) {
    if (!is_contiguous(input) || !is_contiguous(bias) || !is_contiguous(output)) {
		return KW_ERR_INVALID_ARG;
	}
	if (input->rank != 2 || bias->rank != 1 || output->rank != 2) return KW_ERR_INVALID_ARG;
	if (input->sizes[0] != output->sizes[0] || input->sizes[1] != output->sizes[1] || bias->sizes[0] != input->sizes[1]) {
		return KW_ERR_INVALID_ARG;
	}
	if (input->dtype != KW_F32 || bias->dtype != KW_F32 || output->dtype != KW_F32) {
		return KW_ERR_UNSUPPORTED;
	}

	return check_cuda(
		kw::runtime::launch_bias_relu_fp32(
			static_cast<const float*>(input->data),
			static_cast<const float*>(bias->data),
			static_cast<float*>(output->data),
			static_cast<int>(input->sizes[0]), static_cast<int>(input->sizes[1]),
			static_cast<cudaStream_t>(stream)),
		"launch_bias_relu_fp32");
}

int32_t kw_rt_bias_relu_cast(const KwTensorDesc* input, const KwTensorDesc* bias,
	const KwTensorDesc* output, void* stream) {
	if (!is_contiguous(input) || !is_contiguous(bias) || !is_contiguous(output)) {
		return KW_ERR_INVALID_ARG;
	}
	if (input->rank != 2 || bias->rank != 1 || output->rank != 2)
		return KW_ERR_INVALID_ARG;
	if (input->sizes[0] != output->sizes[0] || input->sizes[1] != output->sizes[1] ||
		bias->sizes[0] != input->sizes[1]) {
		return KW_ERR_INVALID_ARG;
	}
	// 内核形参 M / N 使用 int，提前拦截超出 int 上限的尺寸避免静默截断。
	if (input->sizes[0] > std::numeric_limits<int>::max() ||
		input->sizes[1] > std::numeric_limits<int>::max()) {
		return KW_ERR_INVALID_ARG;
	}
	if (input->dtype != KW_F32 || bias->dtype != KW_F32 || output->dtype != KW_F16) {
		return KW_ERR_UNSUPPORTED;
	}

	return check_cuda(
		kw::runtime::launch_bias_relu_cast_f32_to_f16(
			static_cast<const float*>(input->data),
			static_cast<const float*>(bias->data),
			output->data,
			static_cast<int>(input->sizes[0]),
			static_cast<int>(input->sizes[1]),
			static_cast<cudaStream_t>(stream)),
		"launch_bias_relu_cast_f32_to_f16");
}

int32_t kw_rt_silu(const KwTensorDesc* input, const KwTensorDesc* output, void* stream) {
	int64_t total = 0;
	if (int32_t err = validate_same_shape_elemwise_unary(input, output, total); err != KW_OK) {
		return err;
	}
	if (input->dtype == KW_F16) {
		return check_cuda(
			kw::runtime::launch_silu_fp16(
				input->data, output->data, total, static_cast<cudaStream_t>(stream)),
			"launch_silu_fp16");
	}
	return check_cuda(
		kw::runtime::launch_silu_fp32(
			static_cast<const float*>(input->data),
			static_cast<float*>(output->data),
			total, static_cast<cudaStream_t>(stream)),
		"launch_silu_fp32");
}

int32_t kw_rt_mul(const KwTensorDesc* lhs, const KwTensorDesc* rhs,
	const KwTensorDesc* output, void* stream) {
	int64_t total = 0;
	if (int32_t err = validate_same_shape_elemwise_binary(lhs, rhs, output, total); err != KW_OK) {
		return err;
	}
	if (lhs->dtype == KW_F16) {
		return check_cuda(
			kw::runtime::launch_mul_fp16(
				lhs->data, rhs->data, output->data, total, static_cast<cudaStream_t>(stream)),
			"launch_mul_fp16");
	}
	return check_cuda(
		kw::runtime::launch_mul_fp32(
			static_cast<const float*>(lhs->data),
			static_cast<const float*>(rhs->data),
			static_cast<float*>(output->data),
			total, static_cast<cudaStream_t>(stream)),
		"launch_mul_fp32");
}

int32_t kw_rt_add(const KwTensorDesc* lhs, const KwTensorDesc* rhs,
	const KwTensorDesc* output, void* stream) {
	int64_t total = 0;
	if (int32_t err = validate_same_shape_elemwise_binary(lhs, rhs, output, total); err != KW_OK) {
		return err;
	}
	if (lhs->dtype == KW_F16) {
		return check_cuda(
			kw::runtime::launch_add_fp16(
				lhs->data, rhs->data, output->data, total, static_cast<cudaStream_t>(stream)),
			"launch_add_fp16");
	}
	return check_cuda(
		kw::runtime::launch_add_fp32(
			static_cast<const float*>(lhs->data),
			static_cast<const float*>(rhs->data),
			static_cast<float*>(output->data),
			total, static_cast<cudaStream_t>(stream)),
		"launch_add_fp32");
}

int32_t kw_rt_silu_mul(const KwTensorDesc* gate, const KwTensorDesc* up,
	const KwTensorDesc* output, void* stream) {
	int64_t total = 0;
	if (int32_t err = validate_same_shape_elemwise_binary(gate, up, output, total); err != KW_OK) {
		return err;
	}
	if (gate->dtype == KW_F16) {
		return check_cuda(
			kw::runtime::launch_silu_mul_fp16(
				gate->data, up->data, output->data, total, static_cast<cudaStream_t>(stream)),
			"launch_silu_mul_fp16");
	}
	return check_cuda(
		kw::runtime::launch_silu_mul_fp32(
			static_cast<const float*>(gate->data),
			static_cast<const float*>(up->data),
			static_cast<float*>(output->data),
			total, static_cast<cudaStream_t>(stream)),
		"launch_silu_mul_fp32");
}

int32_t kw_rt_softmax(const KwTensorDesc* input, const KwTensorDesc* output, void* stream) {
	if (!is_contiguous(input) || !is_contiguous(output)) return KW_ERR_INVALID_ARG;
	if (input->rank != 2 || output->rank != 2) return KW_ERR_INVALID_ARG;
	if (input->sizes[0] != output->sizes[0] || input->sizes[1] != output->sizes[1]) {
		return KW_ERR_INVALID_ARG;
	}
	// CUDA grid.x 与 Kernel 形参均使用 int，提前拦截超出范围的 M / N。
	if (input->sizes[0] > std::numeric_limits<int>::max() ||
		input->sizes[1] > std::numeric_limits<int>::max()) {
		return KW_ERR_INVALID_ARG;
	}
	const bool dtype_ok = (input->dtype == KW_F32 || input->dtype == KW_F16);
	if (!dtype_ok || output->dtype != input->dtype) return KW_ERR_UNSUPPORTED;

	return check_cuda(
		kw::runtime::launch_softmax(
			input->data, output->data,
			static_cast<KwDType>(input->dtype),
			static_cast<int>(input->sizes[0]),
			static_cast<int>(input->sizes[1]),
			static_cast<cudaStream_t>(stream)),
		"launch_softmax");
}

int32_t kw_rt_transpose(const KwTensorDesc* input, const KwTensorDesc* output,
	const int32_t* perm, void* stream) {
	if (!perm || !is_contiguous(input) || !is_contiguous(output))
		return KW_ERR_INVALID_ARG;
	// 通用核按非原地读写设计，禁止 input 与 output 共享同一设备地址。
	if (input->data == output->data)
		return KW_ERR_INVALID_ARG;
	const int rank = input->rank;
	if (rank < 2 || rank > 4 || output->rank != rank)
		return KW_ERR_INVALID_ARG;

	bool seen[4] = {false, false, false, false};
	for (int i = 0; i < rank; ++i) {
		const int32_t axis = perm[i];
		if (axis < 0 || axis >= rank || seen[axis])
			return KW_ERR_INVALID_ARG;
		seen[axis] = true;
		if (output->sizes[i] != input->sizes[axis])
			return KW_ERR_INVALID_ARG;
	}

	const bool dtype_ok = (input->dtype == KW_F32 || input->dtype == KW_F16);
	if (!dtype_ok || output->dtype != input->dtype)
		return KW_ERR_UNSUPPORTED;

	return check_cuda(
		kw::runtime::launch_transpose(
			input->data, output->data,
			static_cast<KwDType>(input->dtype), rank,
			input->sizes, output->sizes, perm,
			static_cast<cudaStream_t>(stream)),
		"launch_transpose");
}

}  // extern "C"
#include "KernelWeave/Common/ABI.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

KwTensorDesc make_2d_f32(void* ptr, int64_t r, int64_t c) {
    KwTensorDesc d{};
    d.data = ptr;
    d.rank = 2;
    d.dtype = KW_F32;
    d.sizes[0] = r;
    d.sizes[1] = c;
    d.strides[0] = c;
    d.strides[1] = 1;
    return d;
}

KwTensorDesc make_1d_f32(void* ptr, int64_t n) {
    KwTensorDesc d{};
    d.data = ptr;
    d.rank = 1;
    d.dtype = KW_F32;
    d.sizes[0] = n;
    d.strides[0] = 1;
    return d;
}

KwTensorDesc make_2d_f16(void* ptr, int64_t r, int64_t c) {
	KwTensorDesc d{};
	d.data = ptr;
	d.rank = 2;
	d.dtype = KW_F16;
	d.sizes[0] = r;
	d.sizes[1] = c;
	d.strides[0] = c;
	d.strides[1] = 1;
	return d;
}

void check_ok(int32_t status, const char* msg) {
    if (status != KW_OK) {
        std::fprintf(stderr, "FAIL: %s (status=%d)\n", msg, status);
        std::exit(1);
    }
}

void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL: %s (%s)\n", msg, cudaGetErrorString(err));
        std::exit(1);
    }
}

// 用双精度在 CPU 独立算一遍真值，避免用 GPU 自身实现验自己。
std::vector<float> cpu_ref_linear_bias_relu(const std::vector<float>& x,
                                            const std::vector<float>& w,
                                            const std::vector<float>& bias,
                                            int M, int N, int K, bool transpose_b) {
    std::vector<float> out(static_cast<size_t>(M) * N, 0.0f);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                const float b_val = transpose_b ? w[j * K + k] : w[k * N + j];
                acc += static_cast<double>(x[i * K + k]) * static_cast<double>(b_val);
            }
            acc += static_cast<double>(bias[j]);
            out[i * N + j] = acc > 0.0 ? static_cast<float>(acc) : 0.0f;
        }
    }
    return out;
}

std::vector<float> cpu_ref_gemm_fp16(const std::vector<half>& x,
                                     const std::vector<half>& w,
                                     int M, int N, int K, bool transpose_b) {
	std::vector<float> out(static_cast<size_t>(M) * N, 0.0f);
	for (int i = 0; i < M; ++i) {
		for (int j = 0; j < N; ++j) {
			double acc = 0.0;
			for (int k = 0; k < K; ++k) {
				const float a_val = __half2float(x[static_cast<size_t>(i) * K + k]);
				const float b_val = __half2float(
					transpose_b ? w[static_cast<size_t>(j) * K + k]
								: w[static_cast<size_t>(k) * N + j]);
				acc += static_cast<double>(a_val) * static_cast<double>(b_val);
			}
			out[static_cast<size_t>(i) * N + j] = static_cast<float>(acc);
		}
	}
	return out;
}

// 通用 FP16 GEMM 单测：支持人为制造输入/输出地址偏移以验证 16B 回退 tiled 与 32B 降级 general。
void run_fp16_gemm_case(const char* name, int M, int N, int K,
                        bool transpose_b, KwGemmCandidate candidate,
                        size_t a_byte_offset, size_t c_byte_offset,
                        cudaStream_t stream) {
	std::vector<half> h_x(static_cast<size_t>(M) * K);
	std::vector<half> h_w(static_cast<size_t>(N) * K);
	for (size_t i = 0; i < h_x.size(); ++i)
		h_x[i] = __float2half(static_cast<float>((static_cast<int>(i % 9) - 4)) * 0.125f);
	for (size_t i = 0; i < h_w.size(); ++i)
		h_w[i] = __float2half(static_cast<float>((static_cast<int>(i % 7) - 3)) * 0.125f);

	auto ref = cpu_ref_gemm_fp16(h_x, h_w, M, N, K, transpose_b);

	const size_t x_bytes = h_x.size() * sizeof(half);
	const size_t w_bytes = h_w.size() * sizeof(half);
	const size_t c_bytes = ref.size() * sizeof(float);

	void *d_x_raw = nullptr, *d_w = nullptr, *d_c_raw = nullptr;
	check_cuda(cudaMalloc(&d_x_raw, x_bytes + a_byte_offset), "cudaMalloc fp16 x");
	check_cuda(cudaMalloc(&d_w, w_bytes), "cudaMalloc fp16 w");
	check_cuda(cudaMalloc(&d_c_raw, c_bytes + c_byte_offset), "cudaMalloc fp16 c");

	void* d_x = static_cast<uint8_t*>(d_x_raw) + a_byte_offset;
	void* d_c = static_cast<uint8_t*>(d_c_raw) + c_byte_offset;

	check_cuda(cudaMemcpyAsync(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice, stream), "H2D fp16 x");
	check_cuda(cudaMemcpyAsync(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice, stream), "H2D fp16 w");
	check_cuda(cudaMemsetAsync(d_c, 0, c_bytes, stream), "memset fp16 c");

	KwTensorDesc desc_x = make_2d_f16(d_x, M, K);
	KwTensorDesc desc_w = transpose_b ? make_2d_f16(d_w, N, K) : make_2d_f16(d_w, K, N);
	KwTensorDesc desc_c = make_2d_f32(d_c, M, N);

	check_ok(kw_rt_gemm(&desc_x, &desc_w, &desc_c, transpose_b ? 1 : 0, candidate, stream), name);

	std::vector<float> h_c(ref.size(), 0.0f);
	check_cuda(cudaMemcpyAsync(h_c.data(), d_c, c_bytes, cudaMemcpyDeviceToHost, stream), "D2H fp16 c");
	check_cuda(cudaStreamSynchronize(stream), "sync fp16 gemm");

	float max_err = 0.0f;
	for (size_t i = 0; i < ref.size(); ++i) {
		if (!std::isfinite(h_c[i]) || !std::isfinite(ref[i])) {
			std::fprintf(stderr, "FAIL: %s non-finite at %zu\n", name, i);
			std::exit(1);
		}
		max_err = std::max(max_err, std::fabs(h_c[i] - ref[i]));
	}
	std::printf("[PASS] %-28s (%dx%dx%d, trans_b=%d, cand=%d, off=%zu/%zu) max_abs_err=%.3e\n",
		name, M, N, K, transpose_b ? 1 : 0, static_cast<int>(candidate),
		a_byte_offset, c_byte_offset, max_err);
	// WMMA 与 CPU double 累加顺序不同，允许 FP32 累加舍入误差 1e-3
	if (max_err > 1e-3f) {
		std::fprintf(stderr, "FAIL: %s max_err=%.6f > 1e-3\n", name, max_err);
		std::exit(1);
	}

	cudaFree(d_x_raw);
	cudaFree(d_w);
	cudaFree(d_c_raw);
}


void run_case(const char* name, int M, int N, int K, bool transpose_b, cudaStream_t stream) {
    std::vector<float> h_x(static_cast<size_t>(M) * K);
    std::vector<float> h_w(static_cast<size_t>(N) * K);
    std::vector<float> h_b(static_cast<size_t>(N));
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.1f;
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = static_cast<float>((static_cast<int>(i % 11) - 5)) * 0.1f;
    for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = static_cast<float>((static_cast<int>(i % 7) - 3)) * 0.05f;

    auto ref = cpu_ref_linear_bias_relu(h_x, h_w, h_b, M, N, K, transpose_b);

    void *d_x = nullptr, *d_w = nullptr, *d_b = nullptr, *d_out = nullptr;
    check_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "cudaMalloc x");
    check_cuda(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "cudaMalloc w");
    check_cuda(cudaMalloc(&d_b, h_b.size() * sizeof(float)), "cudaMalloc b");
    check_cuda(cudaMalloc(&d_out, ref.size() * sizeof(float)), "cudaMalloc out");

    check_cuda(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "H2D x");
    check_cuda(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "H2D w");
    check_cuda(cudaMemcpyAsync(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "H2D b");

    // 同时验证权重表查找接口
    KwTensorDesc desc_w = transpose_b ? make_2d_f32(d_w, N, K) : make_2d_f32(d_w, K, N);
    KwTensorDesc desc_b = make_1d_f32(d_b, N);
    KwWeightEntry entries[2] = {{"w1", desc_w}, {"b1", desc_b}};
    KwWeightTable table{entries, 2};

    void* looked_up_w = nullptr;
    check_ok(kw_rt_lookup_weight(&table, "w1", &looked_up_w), "lookup w1");
    if (looked_up_w != d_w) {
        std::fprintf(stderr, "FAIL: weight lookup pointer mismatch\n");
        std::exit(1);
    }
    void* missing = nullptr;
    if (kw_rt_lookup_weight(&table, "non_existent", &missing) != KW_ERR_WEIGHT_NOT_FOUND) {
        std::fprintf(stderr, "FAIL: missing weight should return KW_ERR_WEIGHT_NOT_FOUND\n");
        std::exit(1);
    }

    // 图内中间激活全部通过 kw_rt_alloc / kw_rt_free 走流有序异步显存分配。
    void *d_h1 = nullptr, *d_h2 = nullptr;
    const int64_t act_bytes = static_cast<int64_t>(M) * N * static_cast<int64_t>(sizeof(float));
    check_ok(kw_rt_alloc(act_bytes, stream, &d_h1), "alloc h1");
    check_ok(kw_rt_alloc(act_bytes, stream, &d_h2), "alloc h2");

    KwTensorDesc desc_x = make_2d_f32(d_x, M, K);
    KwTensorDesc desc_h1 = make_2d_f32(d_h1, M, N);
    KwTensorDesc desc_h2 = make_2d_f32(d_h2, M, N);
    KwTensorDesc desc_out = make_2d_f32(d_out, M, N);

    check_ok(kw_rt_gemm(&desc_x, &desc_w, &desc_h1, transpose_b ? 1 : 0, KW_GEMM_AUTO, stream), "gemm");
    check_ok(kw_rt_bias_add(&desc_h1, &desc_b, &desc_h2, stream), "bias_add");
    check_ok(kw_rt_relu(&desc_h2, &desc_out, stream), "relu");

    check_ok(kw_rt_free(d_h1, stream), "free h1");
    check_ok(kw_rt_free(d_h2, stream), "free h2");

    std::vector<float> h_out(ref.size(), 0.0f);
    check_cuda(cudaMemcpyAsync(h_out.data(), d_out, ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "D2H out");
    check_cuda(cudaStreamSynchronize(stream), "stream sync");

    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(h_out[i] - ref[i]));
    }
    std::printf("[PASS] %-24s (%dx%dx%d, trans_b=%d) max_abs_err=%.3e\n", name, M, N, K, transpose_b ? 1 : 0, max_err);
    if (max_err > 1e-4f) {
        std::fprintf(stderr, "FAIL: %s max_err=%.6f > 1e-4\n", name, max_err);
        std::exit(1);
    }

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_b);
    cudaFree(d_out);
}

void run_cast_case(cudaStream_t stream) {
	const int M = 37, N = 131;
	const size_t total = static_cast<size_t>(M) * N;
	std::vector<float> h_in(total);
	for (size_t i = 0; i < total; ++i)
		h_in[i] = static_cast<float>((static_cast<int>(i % 19) - 9)) * 0.37f;

	void *d_f32_in = nullptr, *d_f16 = nullptr, *d_f32_out = nullptr, *d_f32_copy = nullptr;
	check_cuda(cudaMalloc(&d_f32_in, total * sizeof(float)), "malloc cast in");
	check_cuda(cudaMalloc(&d_f16, total * sizeof(half)), "malloc cast f16");
	check_cuda(cudaMalloc(&d_f32_out, total * sizeof(float)), "malloc cast out");
	check_cuda(cudaMalloc(&d_f32_copy, total * sizeof(float)), "malloc cast d2d");
	check_cuda(cudaMemcpyAsync(d_f32_in, h_in.data(), total * sizeof(float),
		cudaMemcpyHostToDevice, stream), "H2D cast");

	KwTensorDesc desc_in = make_2d_f32(d_f32_in, M, N);
	KwTensorDesc desc_f16 = make_2d_f16(d_f16, M, N);
	KwTensorDesc desc_out = make_2d_f32(d_f32_out, M, N);
	KwTensorDesc desc_copy = make_2d_f32(d_f32_copy, M, N);

	check_ok(kw_rt_cast(&desc_in, &desc_f16, stream), "cast f32->f16");
	check_ok(kw_rt_cast(&desc_f16, &desc_out, stream), "cast f16->f32");
	check_ok(kw_rt_cast(&desc_in, &desc_copy, stream), "cast f32->f32 d2d");

	std::vector<float> h_out(total), h_copy(total);
	check_cuda(cudaMemcpyAsync(h_out.data(), d_f32_out, total * sizeof(float),
		cudaMemcpyDeviceToHost, stream), "D2H cast out");
	check_cuda(cudaMemcpyAsync(h_copy.data(), d_f32_copy, total * sizeof(float),
		cudaMemcpyDeviceToHost, stream), "D2H cast copy");
	check_cuda(cudaStreamSynchronize(stream), "sync cast");

	for (size_t i = 0; i < total; ++i) {
		const float expected_roundtrip = __half2float(__float2half(h_in[i]));
		if (h_out[i] != expected_roundtrip || h_copy[i] != h_in[i]) {
			std::fprintf(stderr, "FAIL: cast mismatch at %zu\n", i);
			std::exit(1);
		}
	}
	std::printf("[PASS] %-28s (%dx%d f32->f16->f32 & f32->f32 exact)\n", "cast_roundtrip_and_d2d", M, N);

	cudaFree(d_f32_in);
	cudaFree(d_f16);
	cudaFree(d_f32_out);
	cudaFree(d_f32_copy);
}

void run_bias_relu_case(const char* name, int M, int N, cudaStream_t stream) {
	const size_t total = static_cast<size_t>(M) * N;
	std::vector<float> h_in(total), h_bias(N);
	for (size_t i = 0; i < total; ++i)
		h_in[i] = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.13f;
	for (int j = 0; j < N; ++j)
		h_bias[j] = static_cast<float>((j % 11) - 5) * 0.07f;

	void *d_in = nullptr, *d_bias = nullptr, *d_tmp = nullptr;
	void *d_unfused = nullptr, *d_fused = nullptr;
	check_cuda(cudaMalloc(&d_in, total * sizeof(float)), "malloc br in");
	check_cuda(cudaMalloc(&d_bias, static_cast<size_t>(N) * sizeof(float)), "malloc br bias");
	check_cuda(cudaMalloc(&d_tmp, total * sizeof(float)), "malloc br tmp");
	check_cuda(cudaMalloc(&d_unfused, total * sizeof(float)), "malloc br unfused");
	check_cuda(cudaMalloc(&d_fused, total * sizeof(float)), "malloc br fused");
	check_cuda(cudaMemcpyAsync(d_in, h_in.data(), total * sizeof(float),
		cudaMemcpyHostToDevice, stream), "H2D br in");
	check_cuda(cudaMemcpyAsync(d_bias, h_bias.data(), static_cast<size_t>(N) * sizeof(float),
		cudaMemcpyHostToDevice, stream), "H2D br bias");

	KwTensorDesc desc_in = make_2d_f32(d_in, M, N);
	KwTensorDesc desc_bias = make_1d_f32(d_bias, N);
	KwTensorDesc desc_tmp = make_2d_f32(d_tmp, M, N);
	KwTensorDesc desc_unfused = make_2d_f32(d_unfused, M, N);
	KwTensorDesc desc_fused = make_2d_f32(d_fused, M, N);

	// 分别跑拆分链路（bias_add + relu）与融合内核（bias_relu）
	check_ok(kw_rt_bias_add(&desc_in, &desc_bias, &desc_tmp, stream), "br unfused bias_add");
	check_ok(kw_rt_relu(&desc_tmp, &desc_unfused, stream), "br unfused relu");
	check_ok(kw_rt_bias_relu(&desc_in, &desc_bias, &desc_fused, stream), "br fused bias_relu");

	std::vector<float> h_unfused(total), h_fused(total);
	check_cuda(cudaMemcpyAsync(h_unfused.data(), d_unfused, total * sizeof(float),
		cudaMemcpyDeviceToHost, stream), "D2H br unfused");
	check_cuda(cudaMemcpyAsync(h_fused.data(), d_fused, total * sizeof(float),
		cudaMemcpyDeviceToHost, stream), "D2H br fused");
	check_cuda(cudaStreamSynchronize(stream), "sync br");

	for (size_t i = 0; i < total; ++i) {
		if (!std::isfinite(h_fused[i]) || !std::isfinite(h_unfused[i]) ||
			h_fused[i] != h_unfused[i]) {
			std::fprintf(stderr, "FAIL: %s mismatch at %zu (fused=%f, unfused=%f)\n",
				name, i, h_fused[i], h_unfused[i]);
			std::exit(1);
		}
	}
	std::printf("[PASS] %-28s (%dx%d fused vs unfused bit-exact)\n", name, M, N);

	cudaFree(d_in);
	cudaFree(d_bias);
	cudaFree(d_tmp);
	cudaFree(d_unfused);
	cudaFree(d_fused);
}

void run_bias_relu_cast_case(const char* name, int M, int N, cudaStream_t stream) {
	const size_t total = static_cast<size_t>(M) * N;
	std::vector<float> h_in(total), h_bias(N);
	for (size_t i = 0; i < total; ++i)
		h_in[i] = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.13f;
	for (int j = 0; j < N; ++j)
		h_bias[j] = static_cast<float>((j % 11) - 5) * 0.07f;

	void *d_in = nullptr, *d_bias = nullptr, *d_tmp = nullptr;
	void *d_unfused = nullptr, *d_fused = nullptr;
	check_cuda(cudaMalloc(&d_in, total * sizeof(float)), "malloc brc in");
	check_cuda(cudaMalloc(&d_bias, static_cast<size_t>(N) * sizeof(float)), "malloc brc bias");
	check_cuda(cudaMalloc(&d_tmp, total * sizeof(float)), "malloc brc tmp");
	check_cuda(cudaMalloc(&d_unfused, total * sizeof(half)), "malloc brc unfused");
	check_cuda(cudaMalloc(&d_fused, total * sizeof(half)), "malloc brc fused");
	check_cuda(cudaMemcpyAsync(d_in, h_in.data(), total * sizeof(float),
		cudaMemcpyHostToDevice, stream), "H2D brc in");
	check_cuda(cudaMemcpyAsync(d_bias, h_bias.data(), static_cast<size_t>(N) * sizeof(float),
		cudaMemcpyHostToDevice, stream), "H2D brc bias");

	KwTensorDesc desc_in = make_2d_f32(d_in, M, N);
	KwTensorDesc desc_bias = make_1d_f32(d_bias, N);
	KwTensorDesc desc_tmp = make_2d_f32(d_tmp, M, N);
	KwTensorDesc desc_unfused = make_2d_f16(d_unfused, M, N);
	KwTensorDesc desc_fused = make_2d_f16(d_fused, M, N);

	// 分别跑拆分链路（bias_relu + cast）与融合接口（bias_relu_cast）
	check_ok(kw_rt_bias_relu(&desc_in, &desc_bias, &desc_tmp, stream), "brc unfused bias_relu");
	check_ok(kw_rt_cast(&desc_tmp, &desc_unfused, stream), "brc unfused cast");
	check_ok(kw_rt_bias_relu_cast(&desc_in, &desc_bias, &desc_fused, stream), "brc fused");

	// 直接按 uint16_t 原始位模式比对 FP16 输出，避免浮点比较忽略 -0.0/+0.0 等位级差异。
	std::vector<uint16_t> h_unfused(total), h_fused(total);
	check_cuda(cudaMemcpyAsync(h_unfused.data(), d_unfused, total * sizeof(half),
		cudaMemcpyDeviceToHost, stream), "D2H brc unfused");
	check_cuda(cudaMemcpyAsync(h_fused.data(), d_fused, total * sizeof(half),
		cudaMemcpyDeviceToHost, stream), "D2H brc fused");
	check_cuda(cudaStreamSynchronize(stream), "sync brc");

	for (size_t i = 0; i < total; ++i) {
		const half hv = *reinterpret_cast<const half*>(&h_fused[i]);
		if (!std::isfinite(__half2float(hv)) || h_fused[i] != h_unfused[i]) {
			std::fprintf(stderr, "FAIL: %s mismatch at %zu (fused=0x%04x, unfused=0x%04x)\n",
				name, i, h_fused[i], h_unfused[i]);
			std::exit(1);
		}
	}
	std::printf("[PASS] %-28s (%dx%d fused vs unfused bit-exact)\n", name, M, N);

	cudaFree(d_in);
	cudaFree(d_bias);
	cudaFree(d_tmp);
	cudaFree(d_unfused);
	cudaFree(d_fused);
}

void run_bias_relu_cast_invalid_arg_cases(cudaStream_t stream) {
	void* d_buf = nullptr;
	check_cuda(cudaMalloc(&d_buf, 1024), "malloc brc invalid buf");

	KwTensorDesc d_in = make_2d_f32(d_buf, 4, 8);
	KwTensorDesc d_bias_ok = make_1d_f32(d_buf, 8);
	KwTensorDesc d_bias_bad = make_1d_f32(d_buf, 4);
	KwTensorDesc d_out_f32 = make_2d_f32(d_buf, 4, 8);
	KwTensorDesc d_out_f16 = make_2d_f16(d_buf, 4, 8);

	if (kw_rt_bias_relu_cast(&d_in, &d_bias_ok, &d_out_f32, stream) != KW_ERR_UNSUPPORTED) {
		std::fprintf(stderr, "FAIL: bias_relu_cast f32 output should return KW_ERR_UNSUPPORTED\n");
		std::exit(1);
	}
	if (kw_rt_bias_relu_cast(&d_in, &d_bias_bad, &d_out_f16, stream) != KW_ERR_INVALID_ARG) {
		std::fprintf(stderr, "FAIL: bias_relu_cast bias mismatch should return KW_ERR_INVALID_ARG\n");
		std::exit(1);
	}

	std::printf("[PASS] %-28s (f32 output / bias mismatch)\n", "brc_invalid_arg_guards");
	cudaFree(d_buf);
}

void run_swiglu_elemwise_case(const char* name, int M, int N, cudaStream_t stream) {
	const size_t total = static_cast<size_t>(M) * N;
	std::vector<float> h_gate(total), h_up(total), h_res(total);
	for (size_t i = 0; i < total; ++i) {
		h_gate[i] = static_cast<float>((static_cast<int>(i % 23) - 11)) * 0.25f;
		h_up[i] = static_cast<float>((static_cast<int>(i % 19) - 9)) * 0.2f;
		h_res[i] = static_cast<float>((static_cast<int>(i % 17) - 8)) * 0.15f;
	}

	void *d_gate = nullptr, *d_up = nullptr, *d_res = nullptr;
	void *d_silu = nullptr, *d_mul = nullptr, *d_fused = nullptr, *d_add = nullptr;
	const size_t bytes = total * sizeof(float);
	check_cuda(cudaMalloc(&d_gate, bytes), "malloc swiglu gate");
	check_cuda(cudaMalloc(&d_up, bytes), "malloc swiglu up");
	check_cuda(cudaMalloc(&d_res, bytes), "malloc swiglu res");
	check_cuda(cudaMalloc(&d_silu, bytes), "malloc swiglu silu");
	check_cuda(cudaMalloc(&d_mul, bytes), "malloc swiglu mul");
	check_cuda(cudaMalloc(&d_fused, bytes), "malloc swiglu fused");
	check_cuda(cudaMalloc(&d_add, bytes), "malloc swiglu add");

	check_cuda(cudaMemcpyAsync(d_gate, h_gate.data(), bytes, cudaMemcpyHostToDevice, stream), "H2D gate");
	check_cuda(cudaMemcpyAsync(d_up, h_up.data(), bytes, cudaMemcpyHostToDevice, stream), "H2D up");
	check_cuda(cudaMemcpyAsync(d_res, h_res.data(), bytes, cudaMemcpyHostToDevice, stream), "H2D res");

	KwTensorDesc desc_gate = make_2d_f32(d_gate, M, N);
	KwTensorDesc desc_up = make_2d_f32(d_up, M, N);
	KwTensorDesc desc_res = make_2d_f32(d_res, M, N);
	KwTensorDesc desc_silu = make_2d_f32(d_silu, M, N);
	KwTensorDesc desc_mul = make_2d_f32(d_mul, M, N);
	KwTensorDesc desc_fused = make_2d_f32(d_fused, M, N);
	KwTensorDesc desc_add = make_2d_f32(d_add, M, N);

	check_ok(kw_rt_silu(&desc_gate, &desc_silu, stream), "kw_rt_silu");
	check_ok(kw_rt_mul(&desc_silu, &desc_up, &desc_mul, stream), "kw_rt_mul");
	check_ok(kw_rt_silu_mul(&desc_gate, &desc_up, &desc_fused, stream), "kw_rt_silu_mul");
	check_ok(kw_rt_add(&desc_fused, &desc_res, &desc_add, stream), "kw_rt_add");

	std::vector<float> h_silu(total), h_mul(total), h_fused(total), h_add(total);
	check_cuda(cudaMemcpyAsync(h_silu.data(), d_silu, bytes, cudaMemcpyDeviceToHost, stream), "D2H silu");
	check_cuda(cudaMemcpyAsync(h_mul.data(), d_mul, bytes, cudaMemcpyDeviceToHost, stream), "D2H mul");
	check_cuda(cudaMemcpyAsync(h_fused.data(), d_fused, bytes, cudaMemcpyDeviceToHost, stream), "D2H fused");
	check_cuda(cudaMemcpyAsync(h_add.data(), d_add, bytes, cudaMemcpyDeviceToHost, stream), "D2H add");
	check_cuda(cudaStreamSynchronize(stream), "sync swiglu elemwise");

	float max_err = 0.0f;
	for (size_t i = 0; i < total; ++i) {
		const double ref_silu = static_cast<double>(h_gate[i]) / (1.0 + std::exp(-static_cast<double>(h_gate[i])));
		const double ref_mul = ref_silu * static_cast<double>(h_up[i]);
		const double ref_add = ref_mul + static_cast<double>(h_res[i]);

		if (!std::isfinite(h_silu[i]) || !std::isfinite(h_mul[i]) ||
			!std::isfinite(h_fused[i]) || !std::isfinite(h_add[i])) {
			std::fprintf(stderr, "FAIL: %s non-finite at %zu\n", name, i);
			std::exit(1);
		}
		// 融合 silu_mul 与拆分 silu+mul 必须逐位一致。
		if (h_fused[i] != h_mul[i]) {
			std::fprintf(stderr, "FAIL: %s silu_mul != silu+mul at %zu (%f vs %f)\n",
				name, i, h_fused[i], h_mul[i]);
			std::exit(1);
		}
		max_err = std::max(max_err, static_cast<float>(std::fabs(h_silu[i] - ref_silu)));
		max_err = std::max(max_err, static_cast<float>(std::fabs(h_mul[i] - ref_mul)));
		max_err = std::max(max_err, static_cast<float>(std::fabs(h_add[i] - ref_add)));
	}
	if (max_err > 1e-5f) {
		std::fprintf(stderr, "FAIL: %s max_err=%.3e > 1e-5\n", name, max_err);
		std::exit(1);
	}
	std::printf("[PASS] %-28s (%dx%d fused bit-exact) max_abs_err=%.3e\n", name, M, N, max_err);

	cudaFree(d_gate);
	cudaFree(d_up);
	cudaFree(d_res);
	cudaFree(d_silu);
	cudaFree(d_mul);
	cudaFree(d_fused);
	cudaFree(d_add);
}

void run_softmax_fp32_case(const char* name, int M, int N, size_t byte_offset, cudaStream_t stream) {
	const size_t total = static_cast<size_t>(M) * N;
	std::vector<float> h_in(total);
	for (int r = 0; r < M; ++r) {
		// 行内叠加不同偏移（含接近 +80 的大值），验证减最大值防溢出稳定性。
		const float row_shift = static_cast<float>((r % 5) - 1) * 25.0f;
		for (int c = 0; c < N; ++c) {
			const float base = static_cast<float>(((r * 13 + c * 7) % 29) - 14) * 0.2f;
			h_in[static_cast<size_t>(r) * N + c] = base + row_shift;
		}
	}

	const size_t bytes = total * sizeof(float);
	void *d_in_raw = nullptr, *d_out_raw = nullptr;
	check_cuda(cudaMalloc(&d_in_raw, bytes + byte_offset), "malloc softmax f32 in");
	check_cuda(cudaMalloc(&d_out_raw, bytes + byte_offset), "malloc softmax f32 out");
	void* d_in = static_cast<uint8_t*>(d_in_raw) + byte_offset;
	void* d_out = static_cast<uint8_t*>(d_out_raw) + byte_offset;

	check_cuda(cudaMemcpyAsync(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice, stream), "H2D softmax f32");

	KwTensorDesc desc_in = make_2d_f32(d_in, M, N);
	KwTensorDesc desc_out = make_2d_f32(d_out, M, N);
	check_ok(kw_rt_softmax(&desc_in, &desc_out, stream), name);

	std::vector<float> h_out(total, 0.0f);
	check_cuda(cudaMemcpyAsync(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost, stream), "D2H softmax f32");
	check_cuda(cudaStreamSynchronize(stream), "sync softmax f32");

	float max_err = 0.0f;
	double max_sum_err = 0.0;
	for (int r = 0; r < M; ++r) {
		const size_t off = static_cast<size_t>(r) * N;
		double row_max = -1e300;
		for (int c = 0; c < N; ++c) row_max = std::max(row_max, static_cast<double>(h_in[off + c]));
		double row_sum = 0.0;
		for (int c = 0; c < N; ++c) row_sum += std::exp(static_cast<double>(h_in[off + c]) - row_max);

		double out_sum = 0.0;
		for (int c = 0; c < N; ++c) {
			const float got = h_out[off + c];
			const double ref = std::exp(static_cast<double>(h_in[off + c]) - row_max) / row_sum;
			if (!std::isfinite(got)) {
				std::fprintf(stderr, "FAIL: %s non-finite at (%d,%d)\n", name, r, c);
				std::exit(1);
			}
			out_sum += got;
			max_err = std::max(max_err, static_cast<float>(std::fabs(got - ref)));
		}
		max_sum_err = std::max(max_sum_err, std::fabs(out_sum - 1.0));
	}
	if (max_err > 1e-5f || max_sum_err > 1e-5) {
		std::fprintf(stderr, "FAIL: %s max_err=%.3e sum_err=%.3e\n", name, max_err, max_sum_err);
		std::exit(1);
	}
	std::printf("[PASS] %-28s (%dx%d, off=%zu) max_abs_err=%.3e sum_err=%.3e\n",
		name, M, N, byte_offset, max_err, max_sum_err);

	cudaFree(d_in_raw);
	cudaFree(d_out_raw);
}

void run_softmax_fp16_case(const char* name, int M, int N, cudaStream_t stream) {
	const size_t total = static_cast<size_t>(M) * N;
	std::vector<half> h_in(total);
	for (int r = 0; r < M; ++r) {
		for (int c = 0; c < N; ++c) {
			// 整体平移 +20.0：若未减最大值或在 FP16 内直接算 exp(20)，将立刻上溢成 inf。
			const float val = 20.0f + static_cast<float>(((r * 11 + c * 5) % 21) - 10) * 0.25f;
			h_in[static_cast<size_t>(r) * N + c] = __float2half(val);
		}
	}

	const size_t bytes = total * sizeof(half);
	void *d_in = nullptr, *d_out = nullptr;
	check_cuda(cudaMalloc(&d_in, bytes), "malloc softmax f16 in");
	check_cuda(cudaMalloc(&d_out, bytes), "malloc softmax f16 out");
	check_cuda(cudaMemcpyAsync(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice, stream), "H2D softmax f16");

	KwTensorDesc desc_in = make_2d_f16(d_in, M, N);
	KwTensorDesc desc_out = make_2d_f16(d_out, M, N);
	check_ok(kw_rt_softmax(&desc_in, &desc_out, stream), name);

	std::vector<half> h_out(total);
	check_cuda(cudaMemcpyAsync(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost, stream), "D2H softmax f16");
	check_cuda(cudaStreamSynchronize(stream), "sync softmax f16");

	float max_err = 0.0f;
	double max_sum_err = 0.0;
	for (int r = 0; r < M; ++r) {
		const size_t off = static_cast<size_t>(r) * N;
		double row_max = -1e300;
		for (int c = 0; c < N; ++c) {
			row_max = std::max(row_max, static_cast<double>(__half2float(h_in[off + c])));
		}
		double row_sum = 0.0;
		for (int c = 0; c < N; ++c) {
			row_sum += std::exp(static_cast<double>(__half2float(h_in[off + c])) - row_max);
		}
		double out_sum = 0.0;
		for (int c = 0; c < N; ++c) {
			const float got = __half2float(h_out[off + c]);
			const double ref = std::exp(static_cast<double>(__half2float(h_in[off + c])) - row_max) / row_sum;
			if (!std::isfinite(got)) {
				std::fprintf(stderr, "FAIL: %s non-finite at (%d,%d)\n", name, r, c);
				std::exit(1);
			}
			out_sum += got;
			max_err = std::max(max_err, static_cast<float>(std::fabs(got - ref)));
		}
		max_sum_err = std::max(max_sum_err, std::fabs(out_sum - 1.0));
	}
	if (max_err > 2e-3f || max_sum_err > 5e-3) {
		std::fprintf(stderr, "FAIL: %s max_err=%.3e sum_err=%.3e\n", name, max_err, max_sum_err);
		std::exit(1);
	}
	std::printf("[PASS] %-28s (%dx%d shifted +20) max_abs_err=%.3e sum_err=%.3e\n",
		name, M, N, max_err, max_sum_err);

	cudaFree(d_in);
	cudaFree(d_out);
}

void run_v3_2_invalid_arg_cases(cudaStream_t stream) {
	void* d_buf = nullptr;
	check_cuda(cudaMalloc(&d_buf, 1024), "malloc invalid arg buf");

	KwTensorDesc d_1d = make_1d_f32(d_buf, 16);
	KwTensorDesc d_2d_f16_a = make_2d_f16(d_buf, 4, 4);
	KwTensorDesc d_2d_f16_b = make_2d_f16(d_buf, 4, 4);
	KwTensorDesc d_2d_f32_a = make_2d_f32(d_buf, 4, 4);
	KwTensorDesc d_2d_f32_b = make_2d_f32(d_buf, 4, 8);

	if (kw_rt_softmax(&d_1d, &d_1d, stream) != KW_ERR_INVALID_ARG) {
		std::fprintf(stderr, "FAIL: softmax 1D should return KW_ERR_INVALID_ARG\n");
		std::exit(1);
	}
	if (kw_rt_add(&d_2d_f16_a, &d_2d_f32_a, &d_2d_f32_a, stream) != KW_ERR_UNSUPPORTED) {
		std::fprintf(stderr, "FAIL: add mixed dtype should return KW_ERR_UNSUPPORTED\n");
		std::exit(1);
	}
	if (kw_rt_silu_mul(&d_2d_f16_a, &d_2d_f32_a, &d_2d_f16_b, stream) != KW_ERR_UNSUPPORTED) {
		std::fprintf(stderr, "FAIL: silu_mul mixed dtype should return KW_ERR_UNSUPPORTED\n");
		std::exit(1);
	}
	if (kw_rt_mul(&d_2d_f32_a, &d_2d_f32_b, &d_2d_f32_a, stream) != KW_ERR_INVALID_ARG) {
		std::fprintf(stderr, "FAIL: mul shape mismatch should return KW_ERR_INVALID_ARG\n");
		std::exit(1);
	}

	std::printf("[PASS] %-28s (softmax 1D / add f16 / mul mismatch)\n", "v3_2_invalid_arg_guards");
	cudaFree(d_buf);
}

KwTensorDesc make_nd_desc(void* ptr, KwDType dtype, const std::vector<int64_t>& shape) {
	KwTensorDesc d{};
	d.data = ptr;
	d.rank = static_cast<int32_t>(shape.size());
	d.dtype = dtype;
	int64_t stride = 1;
	for (int i = d.rank - 1; i >= 0; --i) {
		d.sizes[i] = shape[i];
		d.strides[i] = stride;
		stride *= shape[i];
	}
	return d;
}

void run_transpose_cases(cudaStream_t stream) {
	// 1. 2D FP32 奇数尺寸 [37, 259] -> [259, 37]
	{
		const int64_t M = 37, N = 259;
		const size_t total = static_cast<size_t>(M * N);
		std::vector<float> h_in(total), h_out(total, 0.0f);
		for (size_t i = 0; i < total; ++i)
			h_in[i] = static_cast<float>(i);

		void *d_in = nullptr, *d_out = nullptr;
		check_cuda(cudaMalloc(&d_in, total * sizeof(float)), "malloc tr2d in");
		check_cuda(cudaMalloc(&d_out, total * sizeof(float)), "malloc tr2d out");
		check_cuda(cudaMemcpyAsync(d_in, h_in.data(), total * sizeof(float),
			cudaMemcpyHostToDevice, stream), "H2D tr2d");

		KwTensorDesc in_d = make_nd_desc(d_in, KW_F32, {M, N});
		KwTensorDesc out_d = make_nd_desc(d_out, KW_F32, {N, M});
		const int32_t perm[2] = {1, 0};
		check_ok(kw_rt_transpose(&in_d, &out_d, perm, stream), "transpose 2d f32");
		check_cuda(cudaMemcpyAsync(h_out.data(), d_out, total * sizeof(float),
			cudaMemcpyDeviceToHost, stream), "D2H tr2d");
		check_cuda(cudaStreamSynchronize(stream), "sync tr2d");

		for (int64_t r = 0; r < M; ++r) {
			for (int64_t c = 0; c < N; ++c) {
				if (h_out[static_cast<size_t>(c * M + r)] != h_in[static_cast<size_t>(r * N + c)]) {
					std::fprintf(stderr, "FAIL: transpose 2d mismatch at (%lld,%lld)\n",
						static_cast<long long>(r), static_cast<long long>(c));
					std::exit(1);
				}
			}
		}
		cudaFree(d_in);
		cudaFree(d_out);
		std::printf("[PASS] %-28s (37x259 f32)\n", "transpose_2d_odd");
	}

	// 2. 3D FP32 [2, 2, 2] perm=[1, 2, 0] 反例 -> 必须精确得到 [0, 4, 1, 5, 2, 6, 3, 7]
	{
		std::vector<float> h_in = {0, 1, 2, 3, 4, 5, 6, 7};
		std::vector<float> h_exp = {0, 4, 1, 5, 2, 6, 3, 7};
		std::vector<float> h_out(8, -1.0f);
		void *d_in = nullptr, *d_out = nullptr;
		check_cuda(cudaMalloc(&d_in, 8 * sizeof(float)), "malloc tr3d in");
		check_cuda(cudaMalloc(&d_out, 8 * sizeof(float)), "malloc tr3d out");
		check_cuda(cudaMemcpyAsync(d_in, h_in.data(), 8 * sizeof(float),
			cudaMemcpyHostToDevice, stream), "H2D tr3d");

		KwTensorDesc in_d = make_nd_desc(d_in, KW_F32, {2, 2, 2});
		KwTensorDesc out_d = make_nd_desc(d_out, KW_F32, {2, 2, 2});
		const int32_t perm[3] = {1, 2, 0};
		check_ok(kw_rt_transpose(&in_d, &out_d, perm, stream), "transpose 3d counterexample");
		check_cuda(cudaMemcpyAsync(h_out.data(), d_out, 8 * sizeof(float),
			cudaMemcpyDeviceToHost, stream), "D2H tr3d");
		check_cuda(cudaStreamSynchronize(stream), "sync tr3d");

		if (h_out != h_exp) {
			std::fprintf(stderr, "FAIL: transpose 3d [2,2,2] perm=[1,2,0] mismatch\n");
			std::exit(1);
		}
		cudaFree(d_in);
		cudaFree(d_out);
		std::printf("[PASS] %-28s ([2,2,2] perm=[1,2,0])\n", "transpose_3d_counterexample");
	}

	// 3. 4D FP16 MHA 往返 [2, 17, 8, 64] <-> [2, 8, 17, 64] 逐比特一致
	{
		const int64_t B = 2, S = 17, H = 8, D = 64;
		const size_t total = static_cast<size_t>(B * S * H * D);
		const size_t bytes = total * sizeof(uint16_t);
		std::vector<uint16_t> h_in(total), h_out(total, 0);
		for (size_t i = 0; i < total; ++i)
			h_in[i] = static_cast<uint16_t>((i * 29 + 7) & 0xFFFF);

		void *d_in = nullptr, *d_mid = nullptr, *d_out = nullptr;
		check_cuda(cudaMalloc(&d_in, bytes), "malloc tr4d in");
		check_cuda(cudaMalloc(&d_mid, bytes), "malloc tr4d mid");
		check_cuda(cudaMalloc(&d_out, bytes), "malloc tr4d out");
		check_cuda(cudaMemcpyAsync(d_in, h_in.data(), bytes,
			cudaMemcpyHostToDevice, stream), "H2D tr4d");

		KwTensorDesc in_d = make_nd_desc(d_in, KW_F16, {B, S, H, D});
		KwTensorDesc mid_d = make_nd_desc(d_mid, KW_F16, {B, H, S, D});
		KwTensorDesc out_d = make_nd_desc(d_out, KW_F16, {B, S, H, D});
		const int32_t perm[4] = {0, 2, 1, 3};
		check_ok(kw_rt_transpose(&in_d, &mid_d, perm, stream), "transpose 4d f16 fwd");
		check_ok(kw_rt_transpose(&mid_d, &out_d, perm, stream), "transpose 4d f16 inv");
		check_cuda(cudaMemcpyAsync(h_out.data(), d_out, bytes,
			cudaMemcpyDeviceToHost, stream), "D2H tr4d");
		check_cuda(cudaStreamSynchronize(stream), "sync tr4d");

		if (h_out != h_in) {
			std::fprintf(stderr, "FAIL: transpose 4d f16 roundtrip bit mismatch\n");
			std::exit(1);
		}
		cudaFree(d_in);
		cudaFree(d_mid);
		cudaFree(d_out);
		std::printf("[PASS] %-28s ([2,17,8,64] f16 bit-exact)\n", "transpose_4d_mha_roundtrip");
	}

	// 4. 非法参数与不支持类型护栏（6 项）
	{
		void *d_a = nullptr, *d_b = nullptr;
		check_cuda(cudaMalloc(&d_a, 1024), "malloc tr guard a");
		check_cuda(cudaMalloc(&d_b, 1024), "malloc tr guard b");
		const int32_t p2[2] = {1, 0};
		const int32_t p_dup[3] = {0, 2, 2};

		KwTensorDesc d_1d = make_1d_f32(d_a, 16);
		KwTensorDesc d_1d_b = make_1d_f32(d_b, 16);
		KwTensorDesc d_2d_a = make_2d_f32(d_a, 4, 8);
		KwTensorDesc d_2d_b = make_2d_f32(d_b, 8, 4);
		KwTensorDesc d_2d_bad = make_2d_f32(d_b, 4, 8);
		KwTensorDesc d_2d_f16 = make_2d_f16(d_b, 8, 4);
		KwTensorDesc d_3d_a = make_nd_desc(d_a, KW_F32, {2, 2, 2});
		KwTensorDesc d_3d_b = make_nd_desc(d_b, KW_F32, {2, 2, 2});

		if (kw_rt_transpose(&d_2d_a, &d_2d_b, nullptr, stream) != KW_ERR_INVALID_ARG ||
			kw_rt_transpose(&d_2d_a, &d_2d_a, p2, stream) != KW_ERR_INVALID_ARG ||
			kw_rt_transpose(&d_1d, &d_1d_b, p2, stream) != KW_ERR_INVALID_ARG ||
			kw_rt_transpose(&d_3d_a, &d_3d_b, p_dup, stream) != KW_ERR_INVALID_ARG ||
			kw_rt_transpose(&d_2d_a, &d_2d_bad, p2, stream) != KW_ERR_INVALID_ARG ||
			kw_rt_transpose(&d_2d_a, &d_2d_f16, p2, stream) != KW_ERR_UNSUPPORTED) {
			std::fprintf(stderr, "FAIL: transpose invalid-arg guard failed\n");
			std::exit(1);
		}
		cudaFree(d_a);
		cudaFree(d_b);
		std::printf("[PASS] %-28s (6 guards)\n", "transpose_invalid_arg_guards");
	}
}

void run_v4_1_4_fp16_elemwise_cases(cudaStream_t stream) {
	const int64_t B = 2, S = 17, H = 64;
	const size_t total = static_cast<size_t>(B * S * H);
	const size_t bytes = total * sizeof(half);
	std::vector<half> h_gate(total), h_up(total);
	for (size_t i = 0; i < total; ++i) {
		h_gate[i] = __float2half_rn(static_cast<float>(static_cast<int>(i % 23) - 11) * 0.25f);
		h_up[i] = __float2half_rn(static_cast<float>(static_cast<int>(i % 19) - 9) * 0.25f);
	}
	// 显式植入 V4 设计定稿中的舍入反例：gate=1.0, up=2.5 -> 必须为 1.8271484375 而非 1.828125。
	h_gate[0] = __float2half_rn(1.0f);
	h_up[0] = __float2half_rn(2.5f);

	void *d_gate = nullptr, *d_up = nullptr, *d_silu = nullptr, *d_unfused = nullptr,
		*d_fused = nullptr, *d_add = nullptr;
	check_cuda(cudaMalloc(&d_gate, bytes), "malloc fp16 gate");
	check_cuda(cudaMalloc(&d_up, bytes), "malloc fp16 up");
	check_cuda(cudaMalloc(&d_silu, bytes), "malloc fp16 silu");
	check_cuda(cudaMalloc(&d_unfused, bytes), "malloc fp16 unfused");
	check_cuda(cudaMalloc(&d_fused, bytes), "malloc fp16 fused");
	check_cuda(cudaMalloc(&d_add, bytes), "malloc fp16 add");

	check_cuda(cudaMemcpyAsync(d_gate, h_gate.data(), bytes, cudaMemcpyHostToDevice, stream), "H2D gate");
	check_cuda(cudaMemcpyAsync(d_up, h_up.data(), bytes, cudaMemcpyHostToDevice, stream), "H2D up");

	KwTensorDesc desc_gate = make_nd_desc(d_gate, KW_F16, {B, S, H});
	KwTensorDesc desc_up = make_nd_desc(d_up, KW_F16, {B, S, H});
	KwTensorDesc desc_silu = make_nd_desc(d_silu, KW_F16, {B, S, H});
	KwTensorDesc desc_unfused = make_nd_desc(d_unfused, KW_F16, {B, S, H});
	KwTensorDesc desc_fused = make_nd_desc(d_fused, KW_F16, {B, S, H});
	KwTensorDesc desc_add = make_nd_desc(d_add, KW_F16, {B, S, H});

	check_ok(kw_rt_silu(&desc_gate, &desc_silu, stream), "silu fp16");
	check_ok(kw_rt_mul(&desc_silu, &desc_up, &desc_unfused, stream), "mul fp16");
	check_ok(kw_rt_silu_mul(&desc_gate, &desc_up, &desc_fused, stream), "silu_mul fp16");
	check_ok(kw_rt_add(&desc_fused, &desc_gate, &desc_add, stream), "add fp16");

	std::vector<uint16_t> h_unfused_bits(total), h_fused_bits(total);
	std::vector<half> h_fused(total), h_add(total);
	check_cuda(cudaMemcpyAsync(h_unfused_bits.data(), d_unfused, bytes, cudaMemcpyDeviceToHost, stream), "D2H unfused");
	check_cuda(cudaMemcpyAsync(h_fused_bits.data(), d_fused, bytes, cudaMemcpyDeviceToHost, stream), "D2H fused");
	check_cuda(cudaMemcpyAsync(h_fused.data(), d_fused, bytes, cudaMemcpyDeviceToHost, stream), "D2H fused half");
	check_cuda(cudaMemcpyAsync(h_add.data(), d_add, bytes, cudaMemcpyDeviceToHost, stream), "D2H add");
	check_cuda(cudaStreamSynchronize(stream), "sync fp16 elemwise");

	if (h_unfused_bits != h_fused_bits) {
		std::fprintf(stderr, "FAIL: fp16 silu_mul fused vs unfused bit mismatch\n");
		std::exit(1);
	}
	const float boundary_val = __half2float(h_fused[0]);
	if (boundary_val != 1.8271484375f) {
		std::fprintf(stderr, "FAIL: fp16 silu_mul boundary got %.9f, expected 1.8271484375\n", boundary_val);
		std::exit(1);
	}
	for (size_t i = 0; i < total; ++i) {
		const float exp_add = __half2float(__float2half_rn(
			__half2float(h_fused[i]) + __half2float(h_gate[i])));
		if (__half2float(h_add[i]) != exp_add) {
			std::fprintf(stderr, "FAIL: fp16 add mismatch at %zu\n", i);
			std::exit(1);
		}
	}

	cudaFree(d_gate);
	cudaFree(d_up);
	cudaFree(d_silu);
	cudaFree(d_unfused);
	cudaFree(d_fused);
	cudaFree(d_add);
	std::printf("[PASS] %-28s ([2,17,64] bit-exact, boundary=%.9f)\n",
		"v4_1_4_fp16_elemwise", boundary_val);
}

}  // namespace

int main() {
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "create stream");

    run_case("aligned_kn", 128, 256, 128, false, stream);
    run_case("aligned_nk_trans_b", 128, 256, 128, true, stream);
    run_case("odd_tail_nk_trans_b", 37, 259, 131, true, stream);

    // FP16 tiled / WMMA 64 & 128 (aligned + general) / 对齐安全回退与降级 / Cast
	run_fp16_gemm_case("fp16_nk_trans_b_tiled", 128, 256, 128, true, KW_GEMM_TILED, 0, 0, stream);
	run_fp16_gemm_case("fp16_wmma_64_aligned", 128, 256, 128, false, KW_GEMM_WMMA_64_ALIGNED, 0, 0, stream);
	run_fp16_gemm_case("fp16_wmma_64_general", 131, 259, 137, false, KW_GEMM_WMMA_64_GENERAL, 0, 0, stream);
	run_fp16_gemm_case("fp16_wmma_128_aligned", 1024, 1024, 128, false, KW_GEMM_WMMA_128_ALIGNED, 0, 0, stream);
	run_fp16_gemm_case("fp16_wmma_128_general", 1027, 1029, 131, false, KW_GEMM_WMMA_128_GENERAL, 0, 0, stream);
	// 编译期选中 WMMA_64_ALIGNED，但运行期输入偏移 2B（非 16B 对齐）-> 应安全回退 tiled
	run_fp16_gemm_case("fp16_unaligned_in_fallback", 128, 256, 128, false, KW_GEMM_WMMA_64_ALIGNED, 2, 0, stream);
	// 编译期选中 WMMA_64_ALIGNED，但运行期输出偏移 16B（非 32B 对齐）-> 应安全降级 wmma_64_general
	run_fp16_gemm_case("fp16_unaligned_out_downgrade", 128, 256, 128, false, KW_GEMM_WMMA_64_ALIGNED, 0, 16, stream);
	run_cast_case(stream);
	run_bias_relu_case("bias_relu_aligned_fp32", 128, 256, stream);
	run_bias_relu_case("bias_relu_odd_tail_fp32", 37, 259, stream);
	run_bias_relu_cast_case("bias_relu_cast_aligned", 128, 256, stream);
	run_bias_relu_cast_case("bias_relu_cast_odd_tail", 37, 259, stream);
	run_bias_relu_cast_invalid_arg_cases(stream);
	run_swiglu_elemwise_case("swiglu_elemwise_odd_fp32", 37, 259, stream);
	run_softmax_fp32_case("softmax_fp32_small_block", 37, 259, 0, stream);
	run_softmax_fp32_case("softmax_fp32_online_vec4", 32, 2048, 0, stream);
	run_softmax_fp32_case("softmax_fp32_unaligned_fb", 16, 1024, 4, stream);
	run_softmax_fp16_case("softmax_fp16_odd_block", 37, 1027, stream);
	run_transpose_cases(stream);
	run_v3_2_invalid_arg_cases(stream);
	run_v4_1_4_fp16_elemwise_cases(stream);

	check_cuda(cudaStreamDestroy(stream), "destroy stream");
	std::printf("All KernelWeave CUDA Runtime unit tests passed!\n");
    return 0;
}
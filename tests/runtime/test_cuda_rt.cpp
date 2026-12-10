#include "KernelWeave/Common/ABI.h"

#include <cuda_runtime.h>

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

}  // namespace

int main() {
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "create stream");

    run_case("aligned_kn", 128, 256, 128, false, stream);
    run_case("aligned_nk_trans_b", 128, 256, 128, true, stream);
    run_case("odd_tail_nk_trans_b", 37, 259, 131, true, stream);

    check_cuda(cudaStreamDestroy(stream), "destroy stream");
    std::printf("All KernelWeave CUDA Runtime V1.1 unit tests passed!\n");
    return 0;
}
#ifndef KERNELWEAVE_COMMON_GEMM_DISPATCH_POLICY_H
#define KERNELWEAVE_COMMON_GEMM_DISPATCH_POLICY_H

#include <cstdint>

#include "KernelWeave/Common/ABI.h"

namespace kw {

// 将硬件相关阈值集中为可配置结构体，避免把单卡数字写死在 Pass 和 Runtime 各处
// 换新显卡时可以按需覆盖此结构体字段
struct GemmDispatchConfig {
    int64_t min_wmma_work = 1024LL * 1024LL;  // 立项实验实证：<1M（如 tiny_64）不进 WMMA
    int64_t small_tile_dim_limit = 1024;      // M < 1024 或 N < 1024 时选 64x64 small tile
    int64_t small_bm = 64;
    int64_t small_bn = 64;
    int64_t small_bk = 32;
    int64_t large_bm = 128;
    int64_t large_bn = 128;
    int64_t large_bk = 32;
};

// 根据静态已知的 dtype、布局和维度选定候选 GEMM 实现（编译期）；运行期指针对齐检查仍由 CUDA launcher 兜底（运行期）
inline KwGemmCandidate selectGemmCandidate(KwDType input_dtype, bool transpose_b,
                                           int64_t M, int64_t N, int64_t K,
                                           const GemmDispatchConfig& cfg = {}) {
    // 只要不是 KW_F16 或者 transpose_b == 1，直接走共享分块路径，无需走 WMMA
    if (input_dtype != KW_F16 || transpose_b) {
        return KW_GEMM_TILED;
    }

    // 用 double 或 int64 防溢出：当前静态推理维度乘积在 int64 范围内安全。
    const double work = static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    if (work < static_cast<double>(cfg.min_wmma_work)) {
        return KW_GEMM_TILED;
    }

    const bool use_small = (M < cfg.small_tile_dim_limit || N < cfg.small_tile_dim_limit);
    if (use_small) {
        const bool aligned = (M % cfg.small_bm == 0) && (N % cfg.small_bn == 0) && (K % cfg.small_bk == 0);
        return aligned ? KW_GEMM_WMMA_64_ALIGNED : KW_GEMM_WMMA_64_GENERAL;
    }

    const bool aligned = (M % cfg.large_bm == 0) && (N % cfg.large_bn == 0) && (K % cfg.large_bk == 0);
    return aligned ? KW_GEMM_WMMA_128_ALIGNED : KW_GEMM_WMMA_128_GENERAL;
}

// 供权重预打包 Pass 调用：只有重排为非转置 [K,N] 后能命中 WMMA，才值得离线重排权重。
inline bool shouldPrepackWeight(KwDType input_dtype, bool transpose_b,
                                int64_t M, int64_t N, int64_t K,
                                const GemmDispatchConfig& cfg = {}) {
    if (!transpose_b) {
        return false;
    }
    return selectGemmCandidate(input_dtype, /*transpose_b=*/false, M, N, K, cfg) != KW_GEMM_TILED;
}

inline const char* gemmCandidateName(KwGemmCandidate candidate) {
    switch (candidate) {
        case KW_GEMM_AUTO: return "auto";
        case KW_GEMM_TILED: return "tiled";
        case KW_GEMM_WMMA_64_ALIGNED: return "wmma_64_aligned";
        case KW_GEMM_WMMA_64_GENERAL: return "wmma_64_general";
        case KW_GEMM_WMMA_128_ALIGNED: return "wmma_128_aligned";
        case KW_GEMM_WMMA_128_GENERAL: return "wmma_128_general";
        default: return "unknown";
    }
}

}  // namespace kw

#endif  // KERNELWEAVE_COMMON_GEMM_DISPATCH_POLICY_H
#ifndef KERNELWEAVE_COMMON_GEMM_DISPATCH_POLICY_H
#define KERNELWEAVE_COMMON_GEMM_DISPATCH_POLICY_H

#include <cmath>
#include <cstdint>
#include <cstring>

#include "KernelWeave/Common/ABI.h"

namespace kw {

// 三策略 GEMM 启发式评分模式：默认保持 V2 基线 work，待独立验证集实测后再决定是否切换默认值。
enum KwGemmPolicy {
	KW_GEMM_POLICY_WORK = 0,
	KW_GEMM_POLICY_LINEAR_UTIL = 1,
	KW_GEMM_POLICY_POWER_UTIL = 2,
};

inline const char* gemmPolicyName(KwGemmPolicy policy) {
	switch (policy) {
		case KW_GEMM_POLICY_WORK: return "work";
		case KW_GEMM_POLICY_LINEAR_UTIL: return "linear-util";
		case KW_GEMM_POLICY_POWER_UTIL: return "power-util";
		default: return "unknown";
	}
}

inline bool parseGemmPolicy(const char* name, KwGemmPolicy& out) {
	if (!name) return false;
	if (std::strcmp(name, "work") == 0) {
		out = KW_GEMM_POLICY_WORK;
		return true;
	}
	if (std::strcmp(name, "linear-util") == 0) {
		out = KW_GEMM_POLICY_LINEAR_UTIL;
		return true;
	}
	if (std::strcmp(name, "power-util") == 0) {
		out = KW_GEMM_POLICY_POWER_UTIL;
		return true;
	}
	return false;
}

// 将硬件相关阈值与策略参数集中收口，确保 PrepackWeightsPass、DispatchGemmPass 与 Runtime AUTO 同源。
struct GemmDispatchConfig {
	int64_t min_wmma_work = 1024LL * 1024LL;	// 立项实验实证：<1M（如 tiny_64）不进 WMMA
	int64_t small_tile_dim_limit = 1024;		// M < 1024 或 N < 1024 时选 64x64 small tile
	int64_t small_bm = 64;
	int64_t small_bn = 64;
	int64_t small_bk = 32;
	int64_t large_bm = 128;
	int64_t large_bn = 128;
	int64_t large_bk = 32;
	KwGemmPolicy policy = KW_GEMM_POLICY_WORK;
	double util_alpha = 0.5;
};

inline int64_t alignUpDim(int64_t dim, int64_t tile) {
	return ((dim + tile - 1) / tile) * tile;
}

// 计算目标 Tile 网格的逻辑有效覆盖率：逻辑 MNK / 补齐后 Tile 网格总工作量。
inline double computeTileUtilization(int64_t M, int64_t N, int64_t K,
	int64_t bm, int64_t bn, int64_t bk) {
	const double work = static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
	const double padded_m = static_cast<double>(alignUpDim(M, bm));
	const double padded_n = static_cast<double>(alignUpDim(N, bn));
	const double padded_k = static_cast<double>(alignUpDim(K, bk));
	const double padded_work = padded_m * padded_n * padded_k;
	return (padded_work > 0.0) ? (work / padded_work) : 0.0;
}

// 根据当前策略计算启发式评分；注意这是人为惩罚评分，不等同于真实硬件执行指令数。
inline double computeGemmScore(int64_t M, int64_t N, int64_t K,
	int64_t bm, int64_t bn, int64_t bk, const GemmDispatchConfig& cfg) {
	const double work = static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
	if (cfg.policy == KW_GEMM_POLICY_WORK) {
		return work;
	}
	const double util = computeTileUtilization(M, N, K, bm, bn, bk);
	if (cfg.policy == KW_GEMM_POLICY_LINEAR_UTIL) {
		return work * util;
	}
	return work * std::pow(util, cfg.util_alpha);
}

// 根据静态已知的 dtype、布局和维度选定候选 GEMM 实现；运行期指针对齐检查仍由 CUDA launcher 兜底。
inline KwGemmCandidate selectGemmCandidate(KwDType input_dtype, bool transpose_b,
	int64_t M, int64_t N, int64_t K, const GemmDispatchConfig& cfg = {}) {
	if (input_dtype != KW_F16 || transpose_b) {
		return KW_GEMM_TILED;
	}

	// 先决定候选 Tile 规格（64x64x32 或 128x128x32），再用对应 Tile 尺寸算覆盖率评分。
	const bool use_small = (M < cfg.small_tile_dim_limit || N < cfg.small_tile_dim_limit);
	const int64_t bm = use_small ? cfg.small_bm : cfg.large_bm;
	const int64_t bn = use_small ? cfg.small_bn : cfg.large_bn;
	const int64_t bk = use_small ? cfg.small_bk : cfg.large_bk;

	const double score = computeGemmScore(M, N, K, bm, bn, bk, cfg);
	if (score < static_cast<double>(cfg.min_wmma_work)) {
		return KW_GEMM_TILED;
	}

	const bool aligned = (M % bm == 0) && (N % bn == 0) && (K % bk == 0);
	if (use_small) {
		return aligned ? KW_GEMM_WMMA_64_ALIGNED : KW_GEMM_WMMA_64_GENERAL;
	}
	return aligned ? KW_GEMM_WMMA_128_ALIGNED : KW_GEMM_WMMA_128_GENERAL;
}

// 供权重预打包 Pass 调用：只有重排为非转置 [K,N] 后能命中 WMMA，才值得离线重排权重。
inline bool shouldPrepackWeight(KwDType input_dtype, bool transpose_b,
	int64_t M, int64_t N, int64_t K, const GemmDispatchConfig& cfg = {}) {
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
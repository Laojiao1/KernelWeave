#include "kernels.h"
#include <cuda_fp16.h>
#include <mma.h>

#include <cstddef>
#include <cstdint>

namespace kw::runtime {
namespace {
using namespace nvcuda;

constexpr int TILE_SIZE = 32;

// 128x128 大 tile 配置：B 的 Shared Memory 行跨度加 8 个 half 错开 LDSM Bank Conflict。
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 32;
constexpr int BN_PADDED = BN + 8;

// 64x64 小 tile 配置：增加中小矩阵与小 M 场景下的活跃 Thread Block 数并降低尾块浪费。
constexpr int SMALL_BM = 64;
constexpr int SMALL_BN = 64;
constexpr int SMALL_BK = 32;
constexpr int SMALL_BN_PADDED = SMALL_BN + 8;

constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

// 统一标量转换辅助，避免纯 CUDA 下直接 static_cast<float>(half) 受编译宏影响。
__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(half v) { return __half2float(v); }

// 1. 通用 Shared Memory Tiling GEMM（同时覆盖 FP32 与 FP16 安全回退 / 转置 B）
template <typename scalar_t>
__global__ void gemm_v1_tiled_kernel(const scalar_t* __restrict__ A, const scalar_t* __restrict__ B,
	float* __restrict__ C, int M, int N, int K) {
	__shared__ float As[TILE_SIZE][TILE_SIZE];
	__shared__ float Bs[TILE_SIZE][TILE_SIZE];

	const int tx = threadIdx.x;
	const int ty = threadIdx.y;
	const int row = blockIdx.y * TILE_SIZE + ty;
	const int col = blockIdx.x * TILE_SIZE + tx;

	float sum = 0.0f;
	const int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
	for (int tile = 0; tile < num_tiles; ++tile) {
		const int a_col = tile * TILE_SIZE + tx;
		const int b_row = tile * TILE_SIZE + ty;

		As[ty][tx] = (row < M && a_col < K) ? to_float(A[static_cast<std::size_t>(row) * K + a_col]) : 0.0f;
		Bs[ty][tx] = (b_row < K && col < N) ? to_float(B[static_cast<std::size_t>(b_row) * N + col]) : 0.0f;
		__syncthreads();

		#pragma unroll
		for (int k = 0; k < TILE_SIZE; ++k) {
			sum += As[ty][k] * Bs[k][tx];
		}
		__syncthreads();
	}

	if (row < M && col < N) {
		C[static_cast<std::size_t>(row) * N + col] = sum;
	}
}

template <typename scalar_t>
__global__ void gemm_v1_tiled_transpose_b_kernel(const scalar_t* __restrict__ A, const scalar_t* __restrict__ B,
	float* __restrict__ C, int M, int N, int K) {
	__shared__ float As[TILE_SIZE][TILE_SIZE];
	__shared__ float Bs[TILE_SIZE][TILE_SIZE];

	const int tx = threadIdx.x;
	const int ty = threadIdx.y;
	const int row = blockIdx.y * TILE_SIZE + ty;
	const int col = blockIdx.x * TILE_SIZE + tx;

	float sum = 0.0f;
	const int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
	for (int tile = 0; tile < num_tiles; ++tile) {
		const int a_col = tile * TILE_SIZE + tx;
		const int b_col = tile * TILE_SIZE + ty;

		As[ty][tx] = (row < M && a_col < K) ? to_float(A[static_cast<std::size_t>(row) * K + a_col]) : 0.0f;
		// Bs[k_local][n_local] 对应全局 B[col][b_col]，即 B[N, K] 的转置视图
		Bs[ty][tx] = (col < N && b_col < K) ? to_float(B[static_cast<std::size_t>(col) * K + b_col]) : 0.0f;
		__syncthreads();

		#pragma unroll
		for (int k = 0; k < TILE_SIZE; ++k) {
			sum += As[ty][k] * Bs[k][tx];
		}
		__syncthreads();
	}

	if (row < M && col < N) {
		C[static_cast<std::size_t>(row) * N + col] = sum;
	}
}

// 2. cp.async 硬件异步搬运辅助（供 WMMA Aligned 双缓冲快路径使用）
__device__ __forceinline__ void copy_global_to_shared_async_16(half* shared_dst,
	const half* global_src) {
	const unsigned shared_addr = static_cast<unsigned>(__cvta_generic_to_shared(shared_dst));
	asm volatile(
		"cp.async.cg.shared.global [%0], [%1], 16;\n"
		:
		: "r"(shared_addr), "l"(global_src)
		: "memory");
}

__device__ __forceinline__ void commit_async_copy_group() {
	asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void wait_for_all_async_copies() {
	asm volatile("cp.async.wait_all;\n" ::: "memory");
}

__device__ __forceinline__ void load_aligned_tile_async(half* As_stage, half* Bs_stage,
	const half* A, const half* B,
	int N, int K, int bk, int block_m, int block_n, int tid) {
	const int a_load_row = tid / 2;
	const int a_load_col = (tid % 2) * 16;
	const std::size_t a_index =
		static_cast<std::size_t>(block_m * BM + a_load_row) * K + bk + a_load_col;

	const int b_load_row = tid / 8;
	const int b_load_col = (tid % 8) * 16;
	const std::size_t b_index =
		static_cast<std::size_t>(bk + b_load_row) * N + block_n * BN + b_load_col;

	#pragma unroll
	for (int vec = 0; vec < 16; vec += 8) {
		copy_global_to_shared_async_16(&As_stage[a_load_row * BK + a_load_col + vec],
			&A[a_index + vec]);
		copy_global_to_shared_async_16(&Bs_stage[b_load_row * BN_PADDED + b_load_col + vec],
			&B[b_index + vec]);
	}
	commit_async_copy_group();
}

__device__ __forceinline__ void load_small_aligned_tile_async(half* As_stage, half* Bs_stage,
	const half* A, const half* B,
	int N, int K, int bk, int block_m, int block_n, int tid) {
	const int a_load_row = tid / 2;
	const int a_load_col = (tid % 2) * 16;
	const std::size_t a_index =
		static_cast<std::size_t>(block_m * SMALL_BM + a_load_row) * K + bk + a_load_col;

	const int b_load_row = tid / 4;
	const int b_load_col = (tid % 4) * 16;
	const std::size_t b_index =
		static_cast<std::size_t>(bk + b_load_row) * N + block_n * SMALL_BN + b_load_col;

	#pragma unroll
	for (int vec = 0; vec < 16; vec += 8) {
		copy_global_to_shared_async_16(&As_stage[a_load_row * SMALL_BK + a_load_col + vec],
			&A[a_index + vec]);
		copy_global_to_shared_async_16(&Bs_stage[b_load_row * SMALL_BN_PADDED + b_load_col + vec],
			&B[b_index + vec]);
	}
	commit_async_copy_group();
}

// 3. WMMA 128x128x32 大 tile Tensor Core 内核（8 warps，FP16 输入 -> FP32 累加输出）
template <bool Aligned>
__global__ void gemm_tensor_core_kernel(const half* __restrict__ A, const half* __restrict__ B,
	float* __restrict__ C, int M, int N, int K) {
	constexpr int Stages = Aligned ? 2 : 1;
	constexpr int BSharedStride = Aligned ? BN_PADDED : BN;
	__shared__ half As[Stages][BM][BK];
	__shared__ half Bs[Stages][BK][BSharedStride];

	const int tid = threadIdx.y * blockDim.x + threadIdx.x;
	const int warp_id = tid / 32;
	const int lane_id = tid % 32;
	const int warp_m = warp_id / 2;
	const int warp_n = warp_id % 2;

	wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[2];
	wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[4];
	wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag[2][4];

	#pragma unroll
	for (int i = 0; i < 2; ++i) {
		#pragma unroll
		for (int j = 0; j < 4; ++j) {
			wmma::fill_fragment(c_frag[i][j], 0.0f);
		}
	}

	const int a_load_row = tid / 2;
	const int a_load_col = (tid % 2) * 16;
	const int b_load_row = tid / 8;
	const int b_load_col = (tid % 8) * 16;

	int read_stage = 0;
	int write_stage = 1;

	if constexpr (Aligned) {
		load_aligned_tile_async(&As[0][0][0], &Bs[0][0][0], A, B, N, K, 0, blockIdx.y, blockIdx.x, tid);
		wait_for_all_async_copies();
		__syncthreads();
	}

	for (int bk = 0; bk < K; bk += BK) {
		if constexpr (Aligned) {
			if (bk + BK < K) {
				load_aligned_tile_async(&As[write_stage][0][0], &Bs[write_stage][0][0],
					A, B, N, K, bk + BK, blockIdx.y, blockIdx.x, tid);
			}
		} else {
			const int global_a_row = blockIdx.y * BM + a_load_row;
			const int global_a_col = bk + a_load_col;
			const std::size_t a_index =
				static_cast<std::size_t>(global_a_row) * K + global_a_col;
			const bool a_vector_ok =
				global_a_row < M && global_a_col + 15 < K && (a_index % 8 == 0);
			if (a_vector_ok) {
				#pragma unroll
				for (int vec = 0; vec < 16; vec += 8) {
					*reinterpret_cast<float4*>(&As[0][a_load_row][a_load_col + vec]) =
						*reinterpret_cast<const float4*>(&A[a_index + vec]);
				}
			} else {
				#pragma unroll
				for (int v = 0; v < 16; ++v) {
					const int col = global_a_col + v;
					As[0][a_load_row][a_load_col + v] =
						(global_a_row < M && col < K)
							? A[static_cast<std::size_t>(global_a_row) * K + col]
							: __float2half(0.0f);
				}
			}

			const int global_b_row = bk + b_load_row;
			const int global_b_col = blockIdx.x * BN + b_load_col;
			const std::size_t b_index =
				static_cast<std::size_t>(global_b_row) * N + global_b_col;
			const bool b_vector_ok =
				global_b_row < K && global_b_col + 15 < N && (b_index % 8 == 0);
			if (b_vector_ok) {
				#pragma unroll
				for (int vec = 0; vec < 16; vec += 8) {
					*reinterpret_cast<float4*>(&Bs[0][b_load_row][b_load_col + vec]) =
						*reinterpret_cast<const float4*>(&B[b_index + vec]);
				}
			} else {
				#pragma unroll
				for (int v = 0; v < 16; ++v) {
					const int col = global_b_col + v;
					Bs[0][b_load_row][b_load_col + v] =
						(global_b_row < K && col < N)
							? B[static_cast<std::size_t>(global_b_row) * N + col]
							: __float2half(0.0f);
				}
			}
			__syncthreads();
		}

		#pragma unroll
		for (int k_step = 0; k_step < BK / WMMA_K; ++k_step) {
			#pragma unroll
			for (int i = 0; i < 2; ++i) {
				const int row = warp_m * 32 + i * WMMA_M;
				wmma::load_matrix_sync(a_frag[i], &As[read_stage][row][k_step * WMMA_K], BK);
			}
			#pragma unroll
			for (int j = 0; j < 4; ++j) {
				const int col = warp_n * 64 + j * WMMA_N;
				wmma::load_matrix_sync(b_frag[j], &Bs[read_stage][k_step * WMMA_K][col], BSharedStride);
			}
			#pragma unroll
			for (int i = 0; i < 2; ++i) {
				#pragma unroll
				for (int j = 0; j < 4; ++j) {
					wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
				}
			}
		}

		if constexpr (Aligned) {
			if (bk + BK < K) {
				wait_for_all_async_copies();
				__syncthreads();
				const int old_read_stage = read_stage;
				read_stage = write_stage;
				write_stage = old_read_stage;
			}
		} else {
			__syncthreads();
		}
	}

	if constexpr (Aligned) {
		#pragma unroll
		for (int i = 0; i < 2; ++i) {
			#pragma unroll
			for (int j = 0; j < 4; ++j) {
				const int row = blockIdx.y * BM + warp_m * 32 + i * WMMA_M;
				const int col = blockIdx.x * BN + warp_n * 64 + j * WMMA_N;
				wmma::store_matrix_sync(&C[static_cast<std::size_t>(row) * N + col],
					c_frag[i][j], N, wmma::mem_row_major);
			}
		}
	} else {
		__shared__ __align__(32) float C_tile[8][WMMA_M][WMMA_N];
		#pragma unroll
		for (int i = 0; i < 2; ++i) {
			#pragma unroll
			for (int j = 0; j < 4; ++j) {
				wmma::store_matrix_sync(&C_tile[warp_id][0][0], c_frag[i][j],
					WMMA_N, wmma::mem_row_major);
				__syncwarp();

				const int tile_row = blockIdx.y * BM + warp_m * 32 + i * WMMA_M;
				const int tile_col = blockIdx.x * BN + warp_n * 64 + j * WMMA_N;
				for (int index = lane_id; index < WMMA_M * WMMA_N; index += 32) {
					const int row = tile_row + index / WMMA_N;
					const int col = tile_col + index % WMMA_N;
					if (row < M && col < N) {
						C[static_cast<std::size_t>(row) * N + col] =
							C_tile[warp_id][index / WMMA_N][index % WMMA_N];
					}
				}
				__syncwarp();
			}
		}
	}
}

// 4. WMMA 64x64x32 小 tile Tensor Core 内核（4 warps，中小矩阵 / 小 M 主力路径）
template <bool Aligned>
__global__ void gemm_tensor_core_small_kernel(const half* __restrict__ A, const half* __restrict__ B,
	float* __restrict__ C, int M, int N, int K) {
	constexpr int Stages = Aligned ? 2 : 1;
	constexpr int BSharedStride = Aligned ? SMALL_BN_PADDED : SMALL_BN;
	__shared__ half As[Stages][SMALL_BM][SMALL_BK];
	__shared__ half Bs[Stages][SMALL_BK][BSharedStride];

	const int tid = threadIdx.y * blockDim.x + threadIdx.x;
	const int warp_id = tid / 32;
	const int lane_id = tid % 32;
	const int warp_m = warp_id / 2;
	const int warp_n = warp_id % 2;

	wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[2];
	wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[2];
	wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag[2][2];

	#pragma unroll
	for (int i = 0; i < 2; ++i) {
		#pragma unroll
		for (int j = 0; j < 2; ++j) {
			wmma::fill_fragment(c_frag[i][j], 0.0f);
		}
	}

	const int a_load_row = tid / 2;
	const int a_load_col = (tid % 2) * 16;
	const int b_load_row = tid / 4;
	const int b_load_col = (tid % 4) * 16;

	int read_stage = 0;
	int write_stage = 1;

	if constexpr (Aligned) {
		load_small_aligned_tile_async(&As[0][0][0], &Bs[0][0][0],
			A, B, N, K, 0, blockIdx.y, blockIdx.x, tid);
		wait_for_all_async_copies();
		__syncthreads();
	}

	for (int bk = 0; bk < K; bk += SMALL_BK) {
		if constexpr (Aligned) {
			if (bk + SMALL_BK < K) {
				load_small_aligned_tile_async(&As[write_stage][0][0], &Bs[write_stage][0][0],
					A, B, N, K, bk + SMALL_BK, blockIdx.y, blockIdx.x, tid);
			}
		} else {
			const int global_a_row = blockIdx.y * SMALL_BM + a_load_row;
			const int global_a_col = bk + a_load_col;
			const std::size_t a_index =
				static_cast<std::size_t>(global_a_row) * K + global_a_col;
			const bool a_vector_ok =
				global_a_row < M && global_a_col + 15 < K && (a_index % 8 == 0);
			if (a_vector_ok) {
				#pragma unroll
				for (int vec = 0; vec < 16; vec += 8) {
					*reinterpret_cast<float4*>(&As[0][a_load_row][a_load_col + vec]) =
						*reinterpret_cast<const float4*>(&A[a_index + vec]);
				}
			} else {
				#pragma unroll
				for (int v = 0; v < 16; ++v) {
					const int col = global_a_col + v;
					As[0][a_load_row][a_load_col + v] =
						(global_a_row < M && col < K)
							? A[static_cast<std::size_t>(global_a_row) * K + col]
							: __float2half(0.0f);
				}
			}

			const int global_b_row = bk + b_load_row;
			const int global_b_col = blockIdx.x * SMALL_BN + b_load_col;
			const std::size_t b_index =
				static_cast<std::size_t>(global_b_row) * N + global_b_col;
			const bool b_vector_ok =
				global_b_row < K && global_b_col + 15 < N && (b_index % 8 == 0);
			if (b_vector_ok) {
				#pragma unroll
				for (int vec = 0; vec < 16; vec += 8) {
					*reinterpret_cast<float4*>(&Bs[0][b_load_row][b_load_col + vec]) =
						*reinterpret_cast<const float4*>(&B[b_index + vec]);
				}
			} else {
				#pragma unroll
				for (int v = 0; v < 16; ++v) {
					const int col = global_b_col + v;
					Bs[0][b_load_row][b_load_col + v] =
						(global_b_row < K && col < N)
							? B[static_cast<std::size_t>(global_b_row) * N + col]
							: __float2half(0.0f);
				}
			}
			__syncthreads();
		}

		#pragma unroll
		for (int k_step = 0; k_step < SMALL_BK / WMMA_K; ++k_step) {
			#pragma unroll
			for (int i = 0; i < 2; ++i) {
				const int row = warp_m * 32 + i * WMMA_M;
				wmma::load_matrix_sync(a_frag[i], &As[read_stage][row][k_step * WMMA_K], SMALL_BK);
			}
			#pragma unroll
			for (int j = 0; j < 2; ++j) {
				const int col = warp_n * 32 + j * WMMA_N;
				wmma::load_matrix_sync(b_frag[j], &Bs[read_stage][k_step * WMMA_K][col], BSharedStride);
			}
			#pragma unroll
			for (int i = 0; i < 2; ++i) {
				#pragma unroll
				for (int j = 0; j < 2; ++j) {
					wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
				}
			}
		}

		if constexpr (Aligned) {
			if (bk + SMALL_BK < K) {
				wait_for_all_async_copies();
				__syncthreads();
				const int old_read_stage = read_stage;
				read_stage = write_stage;
				write_stage = old_read_stage;
			}
		} else {
			__syncthreads();
		}
	}

	if constexpr (Aligned) {
		#pragma unroll
		for (int i = 0; i < 2; ++i) {
			#pragma unroll
			for (int j = 0; j < 2; ++j) {
				const int row = blockIdx.y * SMALL_BM + warp_m * 32 + i * WMMA_M;
				const int col = blockIdx.x * SMALL_BN + warp_n * 32 + j * WMMA_N;
				wmma::store_matrix_sync(&C[static_cast<std::size_t>(row) * N + col],
					c_frag[i][j], N, wmma::mem_row_major);
			}
		}
	} else {
		__shared__ __align__(32) float C_tile[4][WMMA_M][WMMA_N];
		#pragma unroll
		for (int i = 0; i < 2; ++i) {
			#pragma unroll
			for (int j = 0; j < 2; ++j) {
				wmma::store_matrix_sync(&C_tile[warp_id][0][0], c_frag[i][j],
					WMMA_N, wmma::mem_row_major);
				__syncwarp();

				const int tile_row = blockIdx.y * SMALL_BM + warp_m * 32 + i * WMMA_M;
				const int tile_col = blockIdx.x * SMALL_BN + warp_n * 32 + j * WMMA_N;
				for (int index = lane_id; index < WMMA_M * WMMA_N; index += 32) {
					const int row = tile_row + index / WMMA_N;
					const int col = tile_col + index % WMMA_N;
					if (row < M && col < N) {
						C[static_cast<std::size_t>(row) * N + col] =
							C_tile[warp_id][index / WMMA_N][index % WMMA_N];
					}
				}
				__syncwarp();
			}
		}
	}
}

}  // namespace

cudaError_t launch_gemm_fp32(const float* a, const float* b, float* c, int M, int N, int K, bool transpose_b,
	cudaStream_t stream) {
	const dim3 block(TILE_SIZE, TILE_SIZE);
	const dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
	if (transpose_b) {
		gemm_v1_tiled_transpose_b_kernel<float><<<grid, block, 0, stream>>>(a, b, c, M, N, K);
	} else {
		gemm_v1_tiled_kernel<float><<<grid, block, 0, stream>>>(a, b, c, M, N, K);
	}
	return cudaGetLastError();
}

cudaError_t launch_gemm_fp16(const void* a_void, const void* b_void, float* c, int M, int N, int K, bool transpose_b,
	KwGemmCandidate candidate, cudaStream_t stream) {
	const auto* a = static_cast<const half*>(a_void);
	const auto* b = static_cast<const half*>(b_void);

	// 仅在显式请求 WMMA 候选且满足硬件执行安全前提时启动 Tensor Core：
	// 注意这里不再用默认 1M 阈值覆盖编译期性能决策，从而支持 --min-wmma-work 覆盖测试。
	const bool wants_wmma =
		(candidate == KW_GEMM_WMMA_64_ALIGNED || candidate == KW_GEMM_WMMA_64_GENERAL ||
		 candidate == KW_GEMM_WMMA_128_ALIGNED || candidate == KW_GEMM_WMMA_128_GENERAL);

	const std::uintptr_t a_addr = reinterpret_cast<std::uintptr_t>(a);
	const std::uintptr_t b_addr = reinterpret_cast<std::uintptr_t>(b);
	const bool inputs_16b_aligned = (a_addr % alignof(float4) == 0) && (b_addr % alignof(float4) == 0);

	if (wants_wmma && !transpose_b && inputs_16b_aligned) {
		const std::uintptr_t c_addr = reinterpret_cast<std::uintptr_t>(c);
		const bool c_32b_aligned = (c_addr % 32 == 0);

		const bool is_small = (candidate == KW_GEMM_WMMA_64_ALIGNED || candidate == KW_GEMM_WMMA_64_GENERAL);
		if (is_small) {
			const dim3 block(16, 8);
			const dim3 grid((N + SMALL_BN - 1) / SMALL_BN, (M + SMALL_BM - 1) / SMALL_BM);
			const bool can_aligned =
				(candidate == KW_GEMM_WMMA_64_ALIGNED) &&
				(M % SMALL_BM == 0) && (N % SMALL_BN == 0) && (K % SMALL_BK == 0) &&
				c_32b_aligned;
			if (can_aligned) {
				gemm_tensor_core_small_kernel<true><<<grid, block, 0, stream>>>(a, b, c, M, N, K);
			} else {
				gemm_tensor_core_small_kernel<false><<<grid, block, 0, stream>>>(a, b, c, M, N, K);
			}
			return cudaGetLastError();
		} else {
			const dim3 block(16, 16);
			const dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
			const bool can_aligned = (candidate == KW_GEMM_WMMA_128_ALIGNED) && (M % BM == 0) && 
                                     (N % BN == 0) && (K % BK == 0) && c_32b_aligned;
			if (can_aligned) {
				gemm_tensor_core_kernel<true><<<grid, block, 0, stream>>>(a, b, c, M, N, K);
			} else {
				gemm_tensor_core_kernel<false><<<grid, block, 0, stream>>>(a, b, c, M, N, K);
			}
			return cudaGetLastError();
		}
	}

	// 安全回退路径：TILED 候选、transpose_b=true 或输入未满足 16B 对齐时走 FP16 Shared Memory Tiling。
	const dim3 block(TILE_SIZE, TILE_SIZE);
	const dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
	if (transpose_b) {
		gemm_v1_tiled_transpose_b_kernel<half><<<grid, block, 0, stream>>>(a, b, c, M, N, K);
	} else {
		gemm_v1_tiled_kernel<half><<<grid, block, 0, stream>>>(a, b, c, M, N, K);
	}
	return cudaGetLastError();
}

}  // namespace kw::runtime
#include "kernels.h"

namespace kw::runtime {
namespace {

constexpr int TILE_SIZE = 32;

// 非转置 B（[K, N]）：按 32x32 分块协作加载到 Shared Memory，减少 Global Memory 重复读取。
__global__ void gemm_v1_tiled_fp32_kernel(const float* __restrict__ A,
                                          const float* __restrict__ B,
                                          float* __restrict__ C,
                                          int M, int N, int K) {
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

        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// 转置 B（[N, K]）：加载到 Shared Memory 时完成逻辑转置，无需额外运行期转置拷贝。
__global__ void gemm_v1_tiled_transpose_b_fp32_kernel(const float* __restrict__ A,
                                                      const float* __restrict__ B,
                                                      float* __restrict__ C,
                                                      int M, int N, int K) {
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

        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        // Bs[k_local][n_local] 对应全局 B[col][b_col]，即 B[N, K] 的转置视图。
        Bs[ty][tx] = (col < N && b_col < K) ? B[col * K + b_col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

}  // namespace

cudaError_t launch_gemm_fp32(const float* a, const float* b, float* c,
                             int M, int N, int K, bool transpose_b,
                             cudaStream_t stream) {
    const dim3 block(TILE_SIZE, TILE_SIZE);
    const dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    if (transpose_b) {
        gemm_v1_tiled_transpose_b_fp32_kernel<<<grid, block, 0, stream>>>(a, b, c, M, N, K);
    } else {
        gemm_v1_tiled_fp32_kernel<<<grid, block, 0, stream>>>(a, b, c, M, N, K);
    }
    return cudaGetLastError();
}

}  // namespace kw::runtime
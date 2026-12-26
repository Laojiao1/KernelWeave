#ifndef KERNELWEAVE_COMMON_ABI_H
#define KERNELWEAVE_COMMON_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// V3 将 model.so 入口由 6 参数升级为 8 参数（新增 workspace 与 workspace_bytes），二进制不兼容，需显式校验版本。
#define KW_ABI_VERSION 2

// 所有 C ABI 接口统一返回 int32_t 错误码，0 表示成功，非 0 表示具体错误类别。
typedef enum KwStatus {
    KW_OK = 0,
    KW_ERR_INVALID_ARG = 1,
    KW_ERR_UNSUPPORTED = 2,
    KW_ERR_WEIGHT_NOT_FOUND = 3,
    KW_ERR_CUDA = 4,
} KwStatus;

// 采用可扩展枚举而非 bool，V1/V2 使用 F32/F16，后续量化直接向后追加枚举值即可保持 ABI 兼容。
typedef enum KwDType {
    KW_F32 = 0,
    KW_F16 = 1,
    // 后续量化预留：KW_I8 = 2, KW_I32 = 3, KW_FP8_E4M3 = 4
} KwDType;

// 编译期 Dispatch Pass 与运行期 CUDA launcher 共用的候选 kernel 编码。
typedef enum KwGemmCandidate {
    KW_GEMM_AUTO = 0,
    KW_GEMM_TILED = 1,
    KW_GEMM_WMMA_64_ALIGNED = 2,
    KW_GEMM_WMMA_64_GENERAL = 3,
    KW_GEMM_WMMA_128_ALIGNED = 4,
    KW_GEMM_WMMA_128_GENERAL = 5,
} KwGemmCandidate;

// 统一张量描述符：LLVM 降级层在栈上 alloca 填充后按指针传入，避免结构体按值传参的 ABI 复杂度。
typedef struct KwTensorDesc {
    void* data;         // GPU 设备裸指针
    int32_t rank;       // 维度数（支持 1D ~ 4D）
    int32_t dtype;      // KwDType 枚举值
    int64_t sizes[4];   // 各维长度
    int64_t strides[4]; // 各维步长（按元素数量计，非字节数）
} KwTensorDesc;

typedef struct KwWeightEntry {
    const char* name;   // 权重符号名，与 kw.weight @name 和 weights.json 中 name 一一对应
    KwTensorDesc desc;  // 已加载到 GPU 显存中的权重描述符
} KwWeightEntry;

typedef struct KwWeightTable {
    const KwWeightEntry* entries;
    int32_t count;
} KwWeightTable;

// 1. 设备临时显存管理（绑定调用方传入的 cudaStream_t，采用流有序异步分配/释放）
int32_t kw_rt_alloc(int64_t nbytes, void* stream, void** out_ptr);
int32_t kw_rt_free(void* ptr, void* stream);

// 2. 权重表查找（按符号名查 GPU 设备裸指针，找不到返回 KW_ERR_WEIGHT_NOT_FOUND）
int32_t kw_rt_lookup_weight(const KwWeightTable* table, const char* name, void** out_ptr);

// 3. 支持的算子（均只向传入 stream 异步入队，不做隐式全设备同步）
int32_t kw_rt_gemm(const KwTensorDesc* a, const KwTensorDesc* b, const KwTensorDesc* c,
                   int32_t transpose_b, int32_t candidate, void* stream);
int32_t kw_rt_bias_add(const KwTensorDesc* input, const KwTensorDesc* bias,
                       const KwTensorDesc* output, void* stream);
int32_t kw_rt_relu(const KwTensorDesc* input, const KwTensorDesc* output, void* stream);
int32_t kw_rt_cast(const KwTensorDesc* input, const KwTensorDesc* output, void* stream);
int32_t kw_rt_bias_relu(const KwTensorDesc* input, const KwTensorDesc* bias, const KwTensorDesc* output, void* stream);
int32_t kw_rt_bias_relu_cast(const KwTensorDesc* input, const KwTensorDesc* bias, const KwTensorDesc* output, void* stream);
int32_t kw_rt_silu(const KwTensorDesc* input, const KwTensorDesc* output, void* stream);
int32_t kw_rt_mul(const KwTensorDesc* lhs, const KwTensorDesc* rhs, const KwTensorDesc* output, void* stream);
int32_t kw_rt_add(const KwTensorDesc* lhs, const KwTensorDesc* rhs, const KwTensorDesc* output, void* stream);
int32_t kw_rt_silu_mul(const KwTensorDesc* gate, const KwTensorDesc* up, const KwTensorDesc* output, void* stream);
int32_t kw_rt_softmax(const KwTensorDesc* input, const KwTensorDesc* output, void* stream);
int32_t kw_rt_transpose(const KwTensorDesc* input, const KwTensorDesc* output, const int32_t* perm, void* stream);

// 4. model.so 导出的统一推理入口签名（采用数组传参，后续多输入模型无需重编 kw-run）
// V3 起在 stream 前新增调用方预分配并持有的 workspace 裸指针与字节容量。
typedef int32_t (*KwModelForwardFn)(const KwTensorDesc* inputs, int32_t num_inputs,
                                    const KwTensorDesc* outputs, int32_t num_outputs,
                                    const KwWeightTable* weights, 
                                    void* workspace, int64_t workspace_bytes,
                                    void* stream);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // KERNELWEAVE_COMMON_ABI_H
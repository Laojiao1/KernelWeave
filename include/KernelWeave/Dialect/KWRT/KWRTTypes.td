#ifndef KERNELWEAVE_DIALECT_KWRT_KWRTTYPES_TD
#define KERNELWEAVE_DIALECT_KWRT_KWRTTYPES_TD

include "KernelWeave/Dialect/KWRT/KWRTDialect.td"
include "mlir/IR/AttrTypeBase.td"

// 定义 kwrt 方言自定义类型的 TableGen 模板类，用于统一绑定类型类名、文本 IR 助记符与类型特性
class KWRT_Type<string name, string typeMnemonic, list<Trait> traits = []> : TypeDef<KWRT_Dialect, name, traits> {
    let mnemonic = typeMnemonic;
}

// 1. GPU 设备连续缓冲类型：内嵌 RankedTensorType 以保留静态 shape 与 dtype 元信息。
// IR 文本形态：!kw_rt.buffer<tensor<128x256xf32>>
def KWRT_BufferType : KWRT_Type<"Buffer", "buffer"> {
    let summary = "Contiguous GPU device buffer carrying static tensor shape and dtype";
    let parameters = (ins "::mlir::RankedTensorType":$tensorType);
    let assemblyFormat = "`<` $tensorType `>`";
}

// 2. 运行期权重表句柄类型：对应 C ABI 的 const KwWeightTable*。
// IR 文本形态：!kw_rt.weight_table
def KWRT_WeightTableType : KWRT_Type<"WeightTable", "weight_table"> {
	let summary = "Opaque handle to runtime KwWeightTable";
}

// 3. CUDA 流句柄类型：对应 C ABI 的 void* (cudaStream_t)。
// IR 文本形态：!kw_rt.stream
def KWRT_StreamType : KWRT_Type<"Stream", "stream"> {
	let summary = "Opaque handle to caller-provided CUDA stream";
}

// 4. 调用方预分配的静态 Workspace 基址句柄：对应 C ABI 的 void* workspace。
// IR 文本形态：!kw_rt.workspace
def KWRT_WorkspaceType : KWRT_Type<"Workspace", "workspace"> {
	let summary = "Opaque handle to caller-provided static workspace base pointer";
}


#endif // KERNELWEAVE_DIALECT_KWRT_KWRTTYPES_TD
#ifndef KERNELWEAVE_DIALECT_KWRT_KWRTOPS_TD
#define KERNELWEAVE_DIALECT_KWRT_KWRTOPS_TD

include "KernelWeave/Dialect/KWRT/KWRTDialect.td"
include "KernelWeave/Dialect/KWRT/KWRTTypes.td"
include "mlir/IR/CommonAttrConstraints.td"

// 按名称从权重表取出只读 GPU 权重缓冲（对应 kw_rt_lookup_weight）。
def KWRT_GetWeightOp : KWRT_Op<"get_weight"> {
	let summary = "Look up a read-only device buffer from KwWeightTable by name";
	let arguments = (ins
		KWRT_WeightTableType:$weights,
		StrAttr:$name
	);
	let results = (outs KWRT_BufferType:$result);
	let assemblyFormat =
		"$weights attr-dict `:` `(` type($weights) `)` `->` type($result)";
}

// 在指定 stream 上异步申请设备临时缓冲（对应 kw_rt_alloc / cudaMallocAsync）。
def KWRT_AllocOp : KWRT_Op<"alloc"> {
	let summary = "Asynchronously allocate an intermediate GPU device buffer on stream";
	let arguments = (ins KWRT_StreamType:$stream);
	let results = (outs KWRT_BufferType:$result);
	let assemblyFormat = "$stream attr-dict `:` `(` type($stream) `)` `->` type($result)";
}

// 在指定 stream 上异步释放设备临时缓冲（对应 kw_rt_free / cudaFreeAsync）。
def KWRT_DeallocOp : KWRT_Op<"dealloc"> {
	let summary = "Asynchronously free an intermediate GPU device buffer on stream";
	let arguments = (ins
		KWRT_BufferType:$buffer,
		KWRT_StreamType:$stream
	);
	let assemblyFormat =
		"$buffer `,` $stream attr-dict `:` `(` type($buffer) `,` type($stream) `)`";
}

// 从预分配 Workspace 基址按 256B 对齐字节偏移切出静态设备缓冲视图。
def KWRT_WorkspaceViewOp : KWRT_Op<"workspace_view"> {
	let summary = "Slice a static device buffer view from workspace base at a byte offset";
	let arguments = (ins
		KWRT_WorkspaceType:$workspace,
		I64Attr:$offset
	);
	let results = (outs KWRT_BufferType:$result);
	let hasVerifier = 1;
	let assemblyFormat =
		"$workspace attr-dict `:` `(` type($workspace) `)` `->` type($result)";
}

// DPS 风格矩阵乘法：直接写入 dst 缓冲，无 SSA 返回值（对应 kw_rt_gemm）。
def KWRT_GemmOp : KWRT_Op<"gemm"> {
	let summary = "Launch runtime GEMM kernel writing into dst buffer";
	let arguments = (ins
		KWRT_BufferType:$lhs,
		KWRT_BufferType:$rhs,
		KWRT_BufferType:$dst,
		KWRT_StreamType:$stream,
		DefaultValuedAttr<BoolAttr, "false">:$transpose_b,
		DefaultValuedStrAttr<StrAttr, "auto">:$candidate
	);
	let assemblyFormat =
		"$lhs `,` $rhs `,` $dst `,` $stream attr-dict `:` "
		"`(` type($lhs) `,` type($rhs) `,` type($dst) `,` type($stream) `)`";
}

// DPS 风格按列偏置加法：直接写入 dst 缓冲（对应 kw_rt_bias_add）。
def KWRT_BiasAddOp : KWRT_Op<"bias_add"> {
	let summary = "Launch runtime bias_add kernel writing into dst buffer";
	let arguments = (ins
		KWRT_BufferType:$input,
		KWRT_BufferType:$bias,
		KWRT_BufferType:$dst,
		KWRT_StreamType:$stream
	);
	let assemblyFormat =
		"$input `,` $bias `,` $dst `,` $stream attr-dict `:` "
		"`(` type($input) `,` type($bias) `,` type($dst) `,` type($stream) `)`";
}

// DPS 风格 ReLU：直接写入 dst 缓冲（对应 kw_rt_relu）。
def KWRT_ReluOp : KWRT_Op<"relu"> {
	let summary = "Launch runtime relu kernel writing into dst buffer";
	let arguments = (ins
		KWRT_BufferType:$input,
		KWRT_BufferType:$dst,
		KWRT_StreamType:$stream
	);
	let assemblyFormat =
		"$input `,` $dst `,` $stream attr-dict `:` "
		"`(` type($input) `,` type($dst) `,` type($stream) `)`";
}

// DPS 风格显式类型转换与同类型设备拷贝（对应 kw_rt_cast）。
// 注意：向 dst 显存写入具有副作用，严禁标注 Pure。
def KWRT_CastOp : KWRT_Op<"cast"> {
	let summary = "Launch runtime dtype cast or same-dtype device copy into dst buffer";
	let arguments = (ins
		KWRT_BufferType:$input,
		KWRT_BufferType:$dst,
		KWRT_StreamType:$stream
	);
	let assemblyFormat =
		"$input `,` $dst `,` $stream attr-dict `:` "
		"`(` type($input) `,` type($dst) `,` type($stream) `)`";
}

// DPS 风格融合偏置加法与 ReLU：直接写入 dst 缓冲，无 SSA 返回值（对应 kw_rt_bias_relu）。
// 注意：向 dst 显存写入具有副作用，严禁标注 Pure。
def KWRT_BiasReluOp : KWRT_Op<"bias_relu"> {
	let summary = "Launch fused runtime bias_relu kernel writing into dst buffer";
	let arguments = (ins
		KWRT_BufferType:$input,
		KWRT_BufferType:$bias,
		KWRT_BufferType:$dst,
		KWRT_StreamType:$stream
	);
	let assemblyFormat =
		"$input `,` $bias `,` $dst `,` $stream attr-dict `:` "
		"`(` type($input) `,` type($bias) `,` type($dst) `,` type($stream) `)`";
}

#endif // KERNELWEAVE_DIALECT_KWRT_KWRTOPS_TD
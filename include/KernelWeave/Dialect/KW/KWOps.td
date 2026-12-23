#ifndef KERNELWEAVE_DIALECT_KW_KWOPS_TD
#define KERNELWEAVE_DIALECT_KW_KWOPS_TD

include "KernelWeave/Dialect/KW/KWDialect.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// 首批计算图张量约束：必须是有秩张量，且元素类型为 f32 或 f16（V2 无需改 ODS）。
def KW_Tensor : RankedTensorOf<[F32, F16]>;

// 1. 模块顶层外部权重声明（仅记录元信息与离线变换计划，真实字节保存在 weights.bin）。
def KW_WeightOp : KW_Op<"weight", [
	DeclareOpInterfaceMethods<Symbol, ["canDiscardOnUseEmpty"]>
]> {
	let summary = "Declare a symbolic read-only model weight tensor";
	let arguments = (ins
		SymbolNameAttr:$sym_name,
		TypeAttrOf<KW_Tensor>:$value_type,
		DefaultValuedStrAttr<StrAttr, "NK">:$layout,
		DefaultValuedStrAttr<StrAttr, "">:$source,
		DefaultValuedStrAttr<StrAttr, "none">:$transform
	);
	// 文本格式示例：kw.weight @w0 : tensor<128x64xf32> {layout = "NK", transform = "none"}
	let assemblyFormat = "$sym_name `:` $value_type attr-dict";
	let hasVerifier = 1;
}

// 2. 在函数体内按符号名取出对应权重张量，通过 SymbolUserOpInterface 校验符号存在且类型一致。
def KW_GetWeightOp : KW_Op<"get_weight", [
	Pure,
	DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
	let summary = "Materialize a value-semantics tensor from a declared kw.weight symbol";
	let arguments = (ins FlatSymbolRefAttr:$weight);
	let results = (outs KW_Tensor:$result);
	// 文本格式示例：%w = kw.get_weight @w0 : tensor<128x64xf32>
	let assemblyFormat = "$weight attr-dict `:` type($result)";
}

// 3. 2D 矩阵转置，开启 hasCanonicalizer 自动在 --canonicalize 中抵消连续两次转置。
def KW_TransposeOp : KW_Op<"transpose", [Pure]> {
	let summary = "2D matrix transpose";
	let arguments = (ins KW_Tensor:$input);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
	let hasVerifier = 1;
	// 启用规范化钩子，对应 KWOps.cpp 中的 TransposeOp::getCanonicalizationPatterns
	let hasCanonicalizer = 1;
}

// 4. 2D 矩阵乘法：支持 transpose_b 与候选 kernel 标签，输入输出类型独立声明以兼容 FP16->FP32。
def KW_MatMulOp : KW_Op<"matmul", [Pure]> {
	let summary = "2D matrix multiplication with optional transposed RHS";
	let arguments = (ins
		KW_Tensor:$lhs,
		KW_Tensor:$rhs,
		// 默认不转置 RHS；在 .mlir 中写 {transpose_b = true} 可覆盖
		DefaultValuedAttr<BoolAttr, "false">:$transpose_b,
		// 默认 "auto"，由 DispatchGemmPass 填充具体候选 kernel 名称
		DefaultValuedStrAttr<StrAttr, "auto">:$candidate
	);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat =
		"$lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` type($result)";
	let hasVerifier = 1;
}

// 5. 按列广播偏置加法：input[M, N] + bias[N] -> output[M, N]。
def KW_BiasAddOp : KW_Op<"bias_add", [Pure]> {
	let summary = "Add 1D column bias to a 2D tensor";
	let arguments = (ins
		KW_Tensor:$input,
		KW_Tensor:$bias
	);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat =
		"$input `,` $bias attr-dict `:` `(` type($input) `,` type($bias) `)` `->` type($result)";
	let hasVerifier = 1;
}

// 6. 逐元素 ReLU 激活。
def KW_ReluOp : KW_Op<"relu", [Pure]> {
	let summary = "Elementwise ReLU activation";
	let arguments = (ins KW_Tensor:$input);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
	let hasVerifier = 1;
}

// 7. 显示显式元素类型转换（f32 <-> f16）：仅在图层标 Pure，规范化仅消除同类型恒等转换
def KW_CastOp : KW_Op<"cast", [Pure]> {
	let summary = "Explicit elementwise dtype cast between f32 and f16";
	let arguments = (ins KW_Tensor:$input);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
	let hasVerifier = 1;
	// 启用规范化钩子，对应 KWOps.cpp 中的 CastOp::getCanonicalizationPatterns
	let hasCanonicalizer = 1;
}

// 8. 融合按列偏置加法与 ReLU：output[m, n] = max(input[m, n] + bias[n], 0)
// 图层仍为纯值语义（返回新 Tensor），因此标注 Pure，方便后续 CSE/DCE 自动工作
def KW_BiasReluOp : KW_Op<"bias_relu", [Pure]> {
	let summary = "Fused column bias addition and elementwise ReLU";
	let arguments = (ins
		KW_Tensor:$input,
		KW_Tensor:$bias
	);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat = "$input `,` $bias attr-dict `:` `(` type($input) `,` type($bias) `)` `->` type($result)";
	let hasVerifier = 1;
}

// 9. 逐元素 SiLU 激活：x / (1 + exp(-x))，图层纯值语义。
def KW_SiluOp : KW_Op<"silu", [Pure]> {
	let summary = "Elementwise SiLU activation";
	let arguments = (ins KW_Tensor:$input);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
	let hasVerifier = 1;
}

// 10. 同 shape 逐元素乘法（不支持隐式广播），用于 SwiGLU 门控分支汇合。
def KW_MulOp : KW_Op<"mul", [Pure]> {
	let summary = "Elementwise multiplication on matching shapes";
	let arguments = (ins
		KW_Tensor:$lhs,
		KW_Tensor:$rhs
	);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat =
		"$lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` type($result)";
	let hasVerifier = 1;
}

// 11. 同 shape 逐元素加法（不支持隐式广播），用于残差连接。
def KW_AddOp : KW_Op<"add", [Pure]> {
	let summary = "Elementwise addition on matching shapes (residual add)";
	let arguments = (ins
		KW_Tensor:$lhs,
		KW_Tensor:$rhs
	);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat =
		"$lhs `,` $rhs attr-dict `:` `(` type($lhs) `,` type($rhs) `)` `->` type($result)";
	let hasVerifier = 1;
}

// 12. 融合 SwiGLU 门控激活：output = silu(gate) * up。
// 明确命名为 $gate 与 $up（而非 $lhs/$rhs），因为两个操作数不对称，防止融合或 Lowering 时弄反顺序。
def KW_SiluMulOp : KW_Op<"silu_mul", [Pure]> {
	let summary = "Fused SwiGLU activation: silu(gate) * up";
	let arguments = (ins
		KW_Tensor:$gate,
		KW_Tensor:$up
	);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat =
		"$gate `,` $up attr-dict `:` `(` type($gate) `,` type($up) `)` `->` type($result)";
	let hasVerifier = 1;
}

// 13. 2D 末维 Softmax：支持 f32 与 f16（运行期 FP16 规约仍保持 FP32 累加）。
def KW_SoftmaxOp : KW_Op<"softmax", [Pure]> {
	let summary = "Row-wise (last-dim) Softmax on a 2D tensor";
	let arguments = (ins KW_Tensor:$input);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
	let hasVerifier = 1;
}

// 14. 融合按列偏置加法、ReLU 与 F32->F16 缩窄转换：output = f16(max(input + bias, 0))。
// 图层仍为纯值语义，标注 Pure 便于后续 CSE/DCE 自动清理。
def KW_BiasReluCastOp : KW_Op<"bias_relu_cast", [Pure]> {
	let summary = "Fused column bias add, ReLU, and f32-to-f16 cast";
	let arguments = (ins
		KW_Tensor:$input,
		KW_Tensor:$bias
	);
	let results = (outs KW_Tensor:$result);
	let assemblyFormat =
		"$input `,` $bias attr-dict `:` `(` type($input) `,` type($bias) `)` `->` type($result)";
	let hasVerifier = 1;
}

#endif // KERNELWEAVE_DIALECT_KW_KWOPS_TD
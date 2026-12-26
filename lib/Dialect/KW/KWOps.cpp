#include "KernelWeave/Dialect/KW/KWOps.h"

#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/StringSwitch.h"

// 展开由 mlir-tblgen 生成的 Op 类声明/定义；注意同一编译单元内只能包含一次
#define GET_OP_CLASSES
#include "KernelWeave/Dialect/KW/KWOps.cpp.inc"

namespace mlir::kw {
namespace {

// 校验张量必须为全静态正维度（V1/V2 聚焦静态推理图，拒绝动态维度 '?'）。
bool isStaticPositiveTensor(RankedTensorType type) {
	if (!type || !type.hasStaticShape())
		return false;
	for (int64_t dim : type.getShape()) {
		if (dim <= 0)
			return false;
	}
	return true;
}

// 复用校验：同精度 f32/f16 一元逐元素算子（rank 1..4 对齐 KwTensorDesc ABI，静态正维度）。
LogicalResult verifyElemwiseUnary(Operation *op, RankedTensorType inType, RankedTensorType resType) {
	if (!isStaticPositiveTensor(inType) || !isStaticPositiveTensor(resType))
		return op->emitOpError("input and result must have static positive dimensions");
	if (inType.getRank() < 1 || inType.getRank() > 4)
		return op->emitOpError("rank must be between 1 and 4 to match KwTensorDesc ABI, got ")
			<< inType.getRank();
	if (inType != resType)
		return op->emitOpError("result type must match input type");
	if (!inType.getElementType().isF32() && !inType.getElementType().isF16())
		return op->emitOpError("only supports f32 or f16 tensors");
	return success();
}

// 复用校验：同精度 f32/f16 二元逐元素算子（同 shape、同 dtype，拒绝混精度与隐式广播）。
LogicalResult verifyElemwiseBinary(Operation *op, RankedTensorType lhsType,
	RankedTensorType rhsType, RankedTensorType resType) {
	if (!isStaticPositiveTensor(lhsType) || !isStaticPositiveTensor(rhsType) ||
		!isStaticPositiveTensor(resType))
		return op->emitOpError("operands and result must have static positive dimensions");
	if (lhsType.getRank() < 1 || lhsType.getRank() > 4)
		return op->emitOpError("rank must be between 1 and 4 to match KwTensorDesc ABI, got ")
			<< lhsType.getRank();
	if (lhsType != rhsType || lhsType != resType)
		return op->emitOpError("operands and result must have identical shape and element type");
	if (!lhsType.getElementType().isF32() && !lhsType.getElementType().isF16())
		return op->emitOpError("only supports f32 or f16 tensors");
	return success();
}

// 判断置换数组是否为恒等置换 [0, 1, ..., rank-1]。
bool isIdentityPerm(ArrayRef<int64_t> perm) {
	for (size_t i = 0; i < perm.size(); ++i) {
		if (perm[i] != static_cast<int64_t>(i))
			return false;
	}
	return true;
}

// 校验 perm 是否为 [0, rank) 的合法双射（无越界、无重复）。
bool isValidPermutation(ArrayRef<int64_t> perm, int64_t rank) {
	if (static_cast<int64_t>(perm.size()) != rank)
		return false;
	bool seen[4] = {false, false, false, false};
	for (int64_t axis : perm) {
		if (axis < 0 || axis >= rank || seen[axis])
			return false;
		seen[axis] = true;
	}
	return true;
}

// 恒等置换不改变任何数据排列，直接替换为原输入张量。
struct FoldIdentityTransposePattern : public OpRewritePattern<TransposeOp> {
	using OpRewritePattern<TransposeOp>::OpRewritePattern;

	LogicalResult matchAndRewrite(TransposeOp op, PatternRewriter &rewriter) const override {
		if (!isIdentityPerm(op.getPerm()))
			return failure();
		rewriter.replaceOp(op, op.getInput());
		return success();
	}
};

// 连续两次转置组合置换：combined[i] = innerPerm[outerPerm[i]]。
// 仅当 combined 为恒等置换时直接消除（允许 inner 有多消费者）；
// 若非恒等，仅在 inner 独占（hasOneUse）时折叠为单次转置，避免凭空增加显存占用与计算量。
struct ComposeChainedTransposePattern : public OpRewritePattern<TransposeOp> {
	using OpRewritePattern<TransposeOp>::OpRewritePattern;

	LogicalResult matchAndRewrite(TransposeOp outer, PatternRewriter &rewriter) const override {
		auto inner = outer.getInput().getDefiningOp<TransposeOp>();
		if (!inner)
			return failure();
		ArrayRef<int64_t> innerPerm = inner.getPerm();
		ArrayRef<int64_t> outerPerm = outer.getPerm();
		if (innerPerm.size() != outerPerm.size())
			return failure();

		SmallVector<int64_t, 4> combined;
		combined.reserve(outerPerm.size());
		for (int64_t axis : outerPerm)
			combined.push_back(innerPerm[axis]);

		if (isIdentityPerm(combined)) {
			rewriter.replaceOp(outer, inner.getInput());
			return success();
		}
		if (!inner->hasOneUse())
			return failure();
		rewriter.replaceOpWithNewOp<TransposeOp>(
			outer, outer.getResult().getType(), inner.getInput(),
			rewriter.getDenseI64ArrayAttr(combined));
		return success();
	}
};

// 同类型恒等转换无精度损失，直接消除：f32->f32 或 f16->f16 -> %x
// 严禁折叠 f32->f16->f32，因为第一次缩窄已经产生真实 FP16 舍入语义
struct CancelIdentityCastPattern : public OpRewritePattern<CastOp> {
	using OpRewritePattern<CastOp>::OpRewritePattern;

	LogicalResult matchAndRewrite(CastOp op, PatternRewriter &rewriter) const override {
		if (op.getInput().getType() != op.getResult().getType())
			return failure();
		rewriter.replaceOp(op, op.getInput());
		return success();
	}
};

// 恒等 reshape 无语义变化，直接消除：tensor<S> -> tensor<S> 替换为原值。
struct FoldIdentityReshapePattern : public OpRewritePattern<ReshapeOp> {
	using OpRewritePattern<ReshapeOp>::OpRewritePattern;

	LogicalResult matchAndRewrite(ReshapeOp op, PatternRewriter &rewriter) const override {
		if (op.getInput().getType() != op.getResult().getType())
			return failure();
		rewriter.replaceOp(op, op.getInput());
		return success();
	}
};

// 连续 reshape(reshape(x)) 直接绕过内层视图，省去多余的元数据重解释节点。
// 注意绝不手动 erase 内层 op，交由贪心改写驱动按 SSA 使用计数安全回收死节点。
struct FoldChainedReshapePattern : public OpRewritePattern<ReshapeOp> {
	using OpRewritePattern<ReshapeOp>::OpRewritePattern;

	LogicalResult matchAndRewrite(ReshapeOp outer, PatternRewriter &rewriter) const override {
		auto inner = outer.getInput().getDefiningOp<ReshapeOp>();
		if (!inner)
			return failure();
		if (inner.getInput().getType() == outer.getResult().getType()) {
			rewriter.replaceOp(outer, inner.getInput());
			return success();
		}
		rewriter.replaceOpWithNewOp<ReshapeOp>(
			outer, outer.getResult().getType(), inner.getInput());
		return success();
	}
};

} // namespace

// ---------------------------------------------------------------------------
// WeightOp
// ---------------------------------------------------------------------------

bool WeightOp::canDiscardOnUseEmpty() {
	// 模型内部权重 kw.weight 若已无任何 kw.get_weight 符号引用，允许 --symbol-dce 自动清理权重声明
	// （SSA 使用关系决定读旧读取操作能否删除，符号引用关系决定旧权重声明能否删除）
	return true;
}

LogicalResult WeightOp::verify() {
	auto type = llvm::dyn_cast<RankedTensorType>(getValueType());
	if (!isStaticPositiveTensor(type))
		return emitOpError("weight type must have static positive dimensions");
	if (type.getRank() != 1 && type.getRank() != 2)
		return emitOpError("weight rank must be 1 or 2, got ") << type.getRank();

	StringRef layout = getLayout();
	if (layout != "NK" && layout != "KN" && layout != "1D")
		return emitOpError("unsupported layout '") << layout << "', expected NK, KN, or 1D";
	if (layout == "1D" && type.getRank() != 1)
		return emitOpError("layout '1D' requires a 1D tensor");
	if ((layout == "NK" || layout == "KN") && type.getRank() != 2)
		return emitOpError("layout '") << layout << "' requires a 2D tensor";

	StringRef transform = getTransform();
	if (transform != "none" && transform != "transpose_2d")
		return emitOpError("unsupported transform '") << transform
			<< "', expected none or transpose_2d";
	return success();
}

// ---------------------------------------------------------------------------
// GetWeightOp
// ---------------------------------------------------------------------------

LogicalResult GetWeightOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
	// 向上查找最近的 SymbolTable（即顶层 module），确认目标符号存在且是 kw.weight。
	Operation *sym = symbolTable.lookupNearestSymbolFrom(*this, getWeightAttr());
	if (!sym)
		return emitOpError("references undefined weight symbol ") << getWeightAttr();
	auto weightOp = llvm::dyn_cast<WeightOp>(sym);
	if (!weightOp)
		return emitOpError("symbol ") << getWeightAttr() << " is not a kw.weight";
    // 保证函数内取出的张量类型与模块顶层 kw.weight 声明的类型完全一致
	if (weightOp.getValueType() != getResult().getType())
		return emitOpError("result type ") << getResult().getType()
			<< " does not match declared weight type " << weightOp.getValueType();
	return success();
}

// ---------------------------------------------------------------------------
// TransposeOp
// ---------------------------------------------------------------------------

LogicalResult TransposeOp::verify() {
	auto inType = llvm::cast<RankedTensorType>(getInput().getType());
	auto outType = llvm::cast<RankedTensorType>(getResult().getType());
	if (!isStaticPositiveTensor(inType) || !isStaticPositiveTensor(outType))
		return emitOpError("input and result must have static positive dimensions");
	const int64_t rank = inType.getRank();
	if (rank < 2 || rank > 4 || outType.getRank() != rank)
		return emitOpError("transpose requires matching 2D-4D input and result tensors");
	if (inType.getElementType() != outType.getElementType())
		return emitOpError("input and result element types must match");

	ArrayRef<int64_t> perm = getPerm();
	if (!isValidPermutation(perm, rank))
		return emitOpError("perm must be a valid permutation of [0, ") << rank << ")";
	for (int64_t i = 0; i < rank; ++i) {
		if (outType.getDimSize(i) != inType.getDimSize(perm[i]))
			return emitOpError("result shape must be transposed input shape");
	}
	return success();
}

void TransposeOp::getCanonicalizationPatterns(RewritePatternSet &results,
	MLIRContext *context) {
	results.add<FoldIdentityTransposePattern, ComposeChainedTransposePattern>(context);
}

// ---------------------------------------------------------------------------
// MatMulOp
// ---------------------------------------------------------------------------

LogicalResult MatMulOp::verify() {
	auto lhsType = llvm::cast<RankedTensorType>(getLhs().getType());
	auto rhsType = llvm::cast<RankedTensorType>(getRhs().getType());
	auto resType = llvm::cast<RankedTensorType>(getResult().getType());

	if (!isStaticPositiveTensor(lhsType) || !isStaticPositiveTensor(rhsType) ||
		!isStaticPositiveTensor(resType))
		return emitOpError("operands and result must have static positive dimensions");
	if (lhsType.getRank() != 2 || rhsType.getRank() != 2 || resType.getRank() != 2)
		return emitOpError("operands and result must be 2D tensors");
	if (lhsType.getElementType() != rhsType.getElementType())
		return emitOpError("lhs and rhs element types must match");
	// 当前 CUDA GEMM 累加并写出 FP32，因此输出精度要求为 f32（V2 如需 f16 由显式 kw.cast 处理）。
	if (!resType.getElementType().isF32())
		return emitOpError("result element type must be f32");

	const int64_t M = lhsType.getDimSize(0);
	const int64_t K = lhsType.getDimSize(1);
	const bool transB = getTransposeB();
	const int64_t rhsK = transB ? rhsType.getDimSize(1) : rhsType.getDimSize(0);
	const int64_t N = transB ? rhsType.getDimSize(0) : rhsType.getDimSize(1);

	if (rhsK != K)
		return emitOpError("contraction dimension mismatch: lhs K=") << K
			<< ", rhs K=" << rhsK;
	if (resType.getDimSize(0) != M || resType.getDimSize(1) != N)
		return emitOpError("result shape mismatch: expected ") << M << "x" << N
			<< ", got " << resType.getDimSize(0) << "x" << resType.getDimSize(1);

	StringRef cand = getCandidate();
	bool validCand = llvm::StringSwitch<bool>(cand)
		.Cases("auto", "tiled", "wmma_64_aligned", "wmma_64_general",
			"wmma_128_aligned", "wmma_128_general", true)
		.Default(false);
	if (!validCand)
		return emitOpError("invalid candidate attribute '") << cand << "'";
	return success();
}

// ---------------------------------------------------------------------------
// BiasAddOp
// ---------------------------------------------------------------------------

LogicalResult BiasAddOp::verify() {
	auto inType = llvm::cast<RankedTensorType>(getInput().getType());
	auto biasType = llvm::cast<RankedTensorType>(getBias().getType());
	auto resType = llvm::cast<RankedTensorType>(getResult().getType());

	if (!isStaticPositiveTensor(inType) || !isStaticPositiveTensor(biasType) ||
		!isStaticPositiveTensor(resType))
		return emitOpError("operands and result must have static positive dimensions");
	if (inType.getRank() != 2 || biasType.getRank() != 1 || resType.getRank() != 2)
		return emitOpError("expected 2D input, 1D bias, and 2D result");
	if (inType != resType)
		return emitOpError("result type must match input type");
	if (biasType.getElementType() != inType.getElementType())
		return emitOpError("bias element type must match input element type");
	if (biasType.getDimSize(0) != inType.getDimSize(1))
		return emitOpError("bias length ") << biasType.getDimSize(0)
			<< " does not match input columns " << inType.getDimSize(1);
	return success();
}

// ---------------------------------------------------------------------------
// ReluOp
// ---------------------------------------------------------------------------

LogicalResult ReluOp::verify() {
	auto inType = llvm::cast<RankedTensorType>(getInput().getType());
	auto resType = llvm::cast<RankedTensorType>(getResult().getType());
	if (!isStaticPositiveTensor(inType) || !isStaticPositiveTensor(resType))
		return emitOpError("input and result must have static positive dimensions");
	if(inType.getRank() < 1 || inType.getRank() > 4) {
		return emitOpError("rank must be between 1 and 4 to match KwTensorDesc ABI, got ") << inType.getRank();
	}
	if (inType != resType)
		return emitOpError("result type must match input type");
	return success();
}

// ---------------------------------------------------------------------------
// CastOp
// ---------------------------------------------------------------------------
LogicalResult CastOp::verify() {
	auto inType = llvm::cast<RankedTensorType>(getInput().getType());
	auto resType = llvm::cast<RankedTensorType>(getResult().getType());
	if (!isStaticPositiveTensor(inType) || !isStaticPositiveTensor(resType))
		return emitOpError("input and result must have static positive dimensions");
	// 与 ABI.h 中 KwTensorDesc.sizes[4]/strides[4] 严格对齐，提前拦住 0D 或 >=5D 张量
	if (inType.getRank() < 1 || inType.getRank() > 4)
		return emitOpError("rank must be between 1 and 4 to match KwTensorDesc ABI, got ")
			<< inType.getRank();
	if (inType.getShape() != resType.getShape())
		return emitOpError("result shape must match input shape");
	return success();
}

void CastOp::getCanonicalizationPatterns(RewritePatternSet &results,
	MLIRContext *context) {
	results.add<CancelIdentityCastPattern>(context);
}

// ---------------------------------------------------------------------------
// BiasReluOp
// ---------------------------------------------------------------------------
LogicalResult BiasReluOp::verify() {
	auto inType = llvm::cast<RankedTensorType>(getInput().getType());
	auto biasType = llvm::cast<RankedTensorType>(getBias().getType());
	auto resType = llvm::cast<RankedTensorType>(getResult().getType());
	if(!isStaticPositiveTensor(inType) || !isStaticPositiveTensor(biasType) || !isStaticPositiveTensor(resType)) 
		return emitOpError("operands and result must have static positive dimensions");
	if(inType.getRank() != 2 || biasType.getRank() != 1 || resType.getRank() != 2) 
		return emitOpError("expected 2D input, 1D bias, and 2D result");
	if (inType != resType)
		return emitOpError("result type must match input type");
	if (biasType.getElementType() != inType.getElementType())
		return emitOpError("bias element type must match input element type");
	if (biasType.getDimSize(0) != inType.getDimSize(1))
		return emitOpError("bias length ") << biasType.getDimSize(0) << " does not match input columns " << inType.getDimSize(1);
	// 当前 CUDA Runtime 仅实现 FP32 逐元素/融合内核，编译期提前拦截非 f32 输入
	if (!inType.getElementType().isF32())
		return emitOpError("currently only supports f32 tensors");
	return success();
}

// ---------------------------------------------------------------------------
// ReshapeOp
// ---------------------------------------------------------------------------
LogicalResult ReshapeOp::verify() {
	auto inType = llvm::cast<RankedTensorType>(getInput().getType());
	auto resType = llvm::cast<RankedTensorType>(getResult().getType());
	if (!isStaticPositiveTensor(inType) || !isStaticPositiveTensor(resType))
		return emitOpError("input and result must have static positive dimensions");
	// 与 ABI.h 中 KwTensorDesc.sizes[4]/strides[4] 对齐，两端均须为 1D～4D。
	if (inType.getRank() < 1 || inType.getRank() > 4 ||
		resType.getRank() < 1 || resType.getRank() > 4)
		return emitOpError("rank must be between 1 and 4 to match KwTensorDesc ABI");
	if (inType.getElementType() != resType.getElementType())
		return emitOpError("input and result element types must match");
	if (inType.getNumElements() != resType.getNumElements())
		return emitOpError("result element count ") << resType.getNumElements()
			<< " does not match input element count " << inType.getNumElements();
	return success();
}

void ReshapeOp::getCanonicalizationPatterns(RewritePatternSet &results,
	MLIRContext *context) {
	results.add<FoldIdentityReshapePattern, FoldChainedReshapePattern>(context);
}

LogicalResult SiluOp::verify() {
	return verifyElemwiseUnary(
		getOperation(),
		llvm::cast<RankedTensorType>(getInput().getType()),
		llvm::cast<RankedTensorType>(getResult().getType()));
}

LogicalResult MulOp::verify() {
	return verifyElemwiseBinary(
		getOperation(),
		llvm::cast<RankedTensorType>(getLhs().getType()),
		llvm::cast<RankedTensorType>(getRhs().getType()),
		llvm::cast<RankedTensorType>(getResult().getType()));
}

LogicalResult AddOp::verify() {
	return verifyElemwiseBinary(
		getOperation(),
		llvm::cast<RankedTensorType>(getLhs().getType()),
		llvm::cast<RankedTensorType>(getRhs().getType()),
		llvm::cast<RankedTensorType>(getResult().getType()));
}

LogicalResult SiluMulOp::verify() {
	return verifyElemwiseBinary(
		getOperation(),
		llvm::cast<RankedTensorType>(getGate().getType()),
		llvm::cast<RankedTensorType>(getUp().getType()),
		llvm::cast<RankedTensorType>(getResult().getType()));
}

LogicalResult SoftmaxOp::verify() {
	auto inType = llvm::cast<RankedTensorType>(getInput().getType());
	auto resType = llvm::cast<RankedTensorType>(getResult().getType());
	if (!isStaticPositiveTensor(inType) || !isStaticPositiveTensor(resType))
		return emitOpError("input and result must have static positive dimensions");
	if (inType.getRank() != 2 || resType.getRank() != 2)
		return emitOpError("expected 2D input and result for last-dim softmax");
	if (inType != resType)
		return emitOpError("result type must match input type");
	return success();
}

LogicalResult BiasReluCastOp::verify() {
	auto inType = llvm::cast<RankedTensorType>(getInput().getType());
	auto biasType = llvm::cast<RankedTensorType>(getBias().getType());
	auto resType = llvm::cast<RankedTensorType>(getResult().getType());
	if (!isStaticPositiveTensor(inType) || !isStaticPositiveTensor(biasType) ||
		!isStaticPositiveTensor(resType))
		return emitOpError("operands and result must have static positive dimensions");
	if (inType.getRank() != 2 || biasType.getRank() != 1 || resType.getRank() != 2)
		return emitOpError("expected 2D input, 1D bias, and 2D result");
	if (inType.getShape() != resType.getShape())
		return emitOpError("result shape must match input shape");
	if (biasType.getDimSize(0) != inType.getDimSize(1))
		return emitOpError("bias length ") << biasType.getDimSize(0)
			<< " does not match input columns " << inType.getDimSize(1);
	// 当前融合内核严格只实现 f32 输入/偏置累加后缩窄写出 f16，编译期直接拦截其他精度组合。
	if (!inType.getElementType().isF32() || !biasType.getElementType().isF32() ||
		!resType.getElementType().isF16())
		return emitOpError("requires f32 input/bias and f16 result");
	return success();
}

} // namespace mlir::kw
#include "KernelWeave/Dialect/KW/KWDialect.h"
#include "KernelWeave/Dialect/KW/KWOps.h"
#include "KernelWeave/Transforms/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::kw {
namespace {

// 判断 cast 是否为当前融合内核支持的 f32 -> f16 缩窄转换。
static bool isF32ToF16Cast(CastOp castOp) {
	auto inType = llvm::cast<RankedTensorType>(castOp.getInput().getType());
	auto resType = llvm::cast<RankedTensorType>(castOp.getResult().getType());
	return inType.getElementType().isF32() && resType.getElementType().isF16();
}

// 场景 A（2-op）：匹配 %y = kw.cast(f32->f16)(kw.bias_relu(%x, %b))，用于紧跟 --kw-fuse-bias-relu 之后二次融合。
struct FuseBiasReluCastPattern : public OpRewritePattern<CastOp> {
	using OpRewritePattern<CastOp>::OpRewritePattern;

	LogicalResult matchAndRewrite(CastOp castOp, PatternRewriter &rewriter) const override {
		if (!isF32ToF16Cast(castOp))
			return failure();
		auto brOp = castOp.getInput().getDefiningOp<BiasReluOp>();
		if (!brOp)
			return failure();
		// 多消费者保护：中间 FP32 结果若还被其他算子或 return 使用，则不能消除它。
		if (!brOp.getResult().hasOneUse())
			return failure();

		rewriter.replaceOpWithNewOp<BiasReluCastOp>(
			castOp, castOp.getResult().getType(),
			brOp.getInput(), brOp.getBias());
		return success();
	}
};

// 场景 B（3-op）：匹配 %y = kw.cast(f32->f16)(kw.relu(kw.bias_add(%x, %b)))，允许单独开启 Pass 一步完成融合。
struct FuseBiasAddReluCastPattern : public OpRewritePattern<CastOp> {
	using OpRewritePattern<CastOp>::OpRewritePattern;

	LogicalResult matchAndRewrite(CastOp castOp, PatternRewriter &rewriter) const override {
		if (!isF32ToF16Cast(castOp))
			return failure();
		auto reluOp = castOp.getInput().getDefiningOp<ReluOp>();
		if (!reluOp || !reluOp.getResult().hasOneUse())
			return failure();
		auto biasAddOp = reluOp.getInput().getDefiningOp<BiasAddOp>();
		if (!biasAddOp || !biasAddOp.getResult().hasOneUse())
			return failure();
		auto inType = llvm::cast<RankedTensorType>(biasAddOp.getInput().getType());
		if (!inType.getElementType().isF32())
			return failure();

		rewriter.replaceOpWithNewOp<BiasReluCastOp>(
			castOp, castOp.getResult().getType(),
			biasAddOp.getInput(), biasAddOp.getBias());
		return success();
	}
};

struct FuseBiasReluCastPass
	: public PassWrapper<FuseBiasReluCastPass, OperationPass<ModuleOp>> {
	MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseBiasReluCastPass)

	StringRef getArgument() const final {
		return "kw-fuse-bias-relu-cast";
	}

	StringRef getDescription() const final {
		return "Fuse single-use bias_relu/bias_add+relu followed by f32->f16 cast into kw.bias_relu_cast";
	}

	void getDependentDialects(DialectRegistry &registry) const override {
		registry.insert<KWDialect>();
	}

	void runOnOperation() override {
		RewritePatternSet patterns(&getContext());
		patterns.add<FuseBiasReluCastPattern, FuseBiasAddReluCastPattern>(&getContext());
		// 贪心改写驱动自带死代码清理，绝不手动 erase 前驱 op。
		if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns)))) {
			signalPassFailure();
		}
	}
};

} // namespace

void registerFuseBiasReluCastPass() {
	PassRegistration<FuseBiasReluCastPass>();
}

} // namespace mlir::kw
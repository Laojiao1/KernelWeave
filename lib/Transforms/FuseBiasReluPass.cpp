#include "KernelWeave/Dialect/KW/KWDialect.h"
#include "KernelWeave/Dialect/KW/KWOps.h"
#include "KernelWeave/Transforms/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::kw {
namespace {

// 匹配 %r = kw.relu(%b)，其中 %b = kw.bias_add(%x, %bias) 且无其他使用者，
// 将两条独立算子融合为单条 %r = kw.bias_relu(%x, %bias)。
struct FuseBiasAddReluPattern : public OpRewritePattern<ReluOp> {
    using OpRewritePattern<ReluOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(ReluOp reluOp, PatternRewriter &rewriter) const override {
        auto biasAddOp = reluOp.getInput().getDefiningOp<BiasAddOp>();
        if (!biasAddOp) return failure();
        // 多消费者保护：检查 BiasAdd 结果的使用次数，只有单使用者时才允许融合
        if (!biasAddOp.getResult().hasOneUse()) return failure();
        // 当前融合 CUDA Kernel 实现为 FP32，非 F32 保持原样不融合
        auto inType = llvm::cast<RankedTensorType>(biasAddOp.getInput().getType());
		if (!inType.getElementType().isF32()) return failure();

		rewriter.replaceOpWithNewOp<BiasReluOp>(
			reluOp, reluOp.getResult().getType(),
			biasAddOp.getInput(), biasAddOp.getBias());
		return success();
	}
};

struct FuseBiasReluPass : public PassWrapper<FuseBiasReluPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseBiasReluPass)
    StringRef getArgument() const final {
		return "kw-fuse-bias-relu";
	}

	StringRef getDescription() const final {
		return "Fuse single-use kw.bias_add followed by kw.relu into kw.bias_relu";
	}

    void getDependentDialects(DialectRegistry &registry) const override {
		registry.insert<KWDialect>();
	}

    void runOnOperation() override {
        RewritePatternSet patterns(&getContext());
        patterns.add<FuseBiasAddReluPattern>(&getContext());
        if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns)))) { // 这里自带 SSA DCE
			signalPassFailure();
		}
    }
};
    
} // namespace

void registerFuseBiasReluPass() {
	PassRegistration<FuseBiasReluPass>();
}

} // namespace mlir::kw
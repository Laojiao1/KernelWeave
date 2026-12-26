#include "KernelWeave/Dialect/KW/KWDialect.h"
#include "KernelWeave/Dialect/KW/KWOps.h"
#include "KernelWeave/Transforms/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::kw {
namespace {

// 匹配单消费者 kw.silu 紧接 kw.mul 的两种交换顺序：
//   1) kw.mul(kw.silu(%gate), %up) -> kw.silu_mul(%gate, %up)
//   2) kw.mul(%up, kw.silu(%gate)) -> kw.silu_mul(%gate, %up)
struct FuseSiluMulPattern : public OpRewritePattern<MulOp> {
	using OpRewritePattern<MulOp>::OpRewritePattern;

	LogicalResult matchAndRewrite(MulOp mulOp, PatternRewriter &rewriter) const override {
		auto inType = llvm::cast<RankedTensorType>(mulOp.getResult().getType());
		if (!inType.getElementType().isF32() && !inType.getElementType().isF16())
			return failure();

		// 优先尝试 lhs 为 silu；不满足单消费者时再尝试 rhs，确保交换律两边都能融合。
		if (auto lhsSilu = mulOp.getLhs().getDefiningOp<SiluOp>()) {
			if (lhsSilu.getResult().hasOneUse()) {
				rewriter.replaceOpWithNewOp<SiluMulOp>(
					mulOp, mulOp.getResult().getType(),
					lhsSilu.getInput(), mulOp.getRhs());
				return success();
			}
		}
		if (auto rhsSilu = mulOp.getRhs().getDefiningOp<SiluOp>()) {
			if (rhsSilu.getResult().hasOneUse()) {
				rewriter.replaceOpWithNewOp<SiluMulOp>(
					mulOp, mulOp.getResult().getType(),
					rhsSilu.getInput(), mulOp.getLhs());
				return success();
			}
		}
		return failure();
	}
};

struct FuseSiluMulPass : public PassWrapper<FuseSiluMulPass, OperationPass<ModuleOp>> {
	MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseSiluMulPass)

	StringRef getArgument() const final {
		return "kw-fuse-silu-mul";
	}

	StringRef getDescription() const final {
		return "Fuse single-use kw.silu followed by kw.mul into kw.silu_mul";
	}

	void getDependentDialects(DialectRegistry &registry) const override {
		registry.insert<KWDialect>();
	}

	void runOnOperation() override {
		RewritePatternSet patterns(&getContext());
		patterns.add<FuseSiluMulPattern>(&getContext());
		// 贪心改写驱动在替换完 mulOp 后会自动回收失去使用者的死 kw.silu 节点。
		if (failed(applyPatternsAndFoldGreedily(getOperation(), std::move(patterns)))) {
			signalPassFailure();
		}
	}
};

} // namespace

void registerFuseSiluMulPass() {
	PassRegistration<FuseSiluMulPass>();
}

} // namespace mlir::kw
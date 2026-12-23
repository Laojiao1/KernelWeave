#include "KernelWeave/Common/GemmDispatchPolicy.h"
#include "KernelWeave/Dialect/KW/KWOps.h"
#include "KernelWeave/Transforms/Passes.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <cmath>
#include <string>

namespace mlir::kw {
namespace {

struct DispatchGemmPass : public PassWrapper<DispatchGemmPass, OperationPass<ModuleOp>> {
	MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DispatchGemmPass);

	// 含 Option 成员的 PassWrapper 必须显式提供默认构造与拷贝构造，供 Pass::clone() 使用
	DispatchGemmPass() = default;
	DispatchGemmPass(const DispatchGemmPass &other) : PassWrapper(other) {}

	Option<int64_t> minWmmaWork{*this, "min-wmma-work",
		llvm::cl::desc("Minimum M*N*K work required to select WMMA"),
		llvm::cl::init(::kw::GemmDispatchConfig{}.min_wmma_work) // 设定默认值
	};

	Option<int64_t> smallTileDimLimit{*this, "small-tile-dim-limit",
		llvm::cl::desc("M/N threshold separating 64x64 and 128x128 WMMA tiles"),
		llvm::cl::init(::kw::GemmDispatchConfig{}.small_tile_dim_limit)
	};

	Option<std::string> gemmPolicy{*this, "gemm-policy",
		llvm::cl::desc("GEMM dispatch score policy: work, linear-util, or power-util"),
		llvm::cl::init(::kw::gemmPolicyName(::kw::GemmDispatchConfig{}.policy))
	};

	Option<double> gemmUtilAlpha{*this, "gemm-util-alpha",
		llvm::cl::desc("Exponent alpha for power-util GEMM policy (must be finite and >= 0)"),
		llvm::cl::init(::kw::GemmDispatchConfig{}.util_alpha)
	};

	StringRef getArgument() const final { 
		return "kw-dispatch-gemm"; 
	}

	StringRef getDescription() const final {
		return "Annotate kw.matmul ops with candidate kernel using shared GemmDispatchPolicy";
	}

	void runOnOperation() override {
		::kw::GemmDispatchConfig cfg;
		cfg.min_wmma_work = minWmmaWork;
		cfg.small_tile_dim_limit = smallTileDimLimit;

		// 解析与 Fail-Fast 校验
		ModuleOp module = getOperation();
		if (!::kw::parseGemmPolicy(gemmPolicy.c_str(), cfg.policy)) {
			module.emitError("unsupported gemm-policy '")
				<< gemmPolicy << "', expected work, linear-util, or power-util";
			signalPassFailure();
			return;
		}
		if (!std::isfinite(gemmUtilAlpha) || gemmUtilAlpha < 0.0) {
			module.emitError("gemm-util-alpha must be a finite non-negative number, got ")
				<< gemmUtilAlpha;
			signalPassFailure();
			return;
		}
		cfg.util_alpha = gemmUtilAlpha;

		getOperation().walk([&](MatMulOp op) { // MLIR 内置的递归遍历器，自动检查回调 Lambda 的参数类型 MatMulOp
			// 仅对 auto 节点自动填充，保留手工显式指定的 candidate 便于消融实验
			if (op.getCandidate() != "auto") return;

			auto lhsType = llvm::cast<RankedTensorType>(op.getLhs().getType()); // [M, K]
			auto resType = llvm::cast<RankedTensorType>(op.getResult().getType()); // [M, N]

			const KwDType inputDtype = lhsType.getElementType().isF16() ? KW_F16 : KW_F32;
			const int64_t M = resType.getDimSize(0);
			const int64_t N = resType.getDimSize(1);
			const int64_t K = lhsType.getDimSize(1);

			KwGemmCandidate selected = ::kw::selectGemmCandidate(inputDtype, op.getTransposeB(), M, N, K, cfg);
			op.setCandidate(::kw::gemmCandidateName(selected));
		});
	}
	
};

} // namespace

void registerDispatchGemmPass() {
	PassRegistration<DispatchGemmPass>();
}

} // namespace mlir::kw
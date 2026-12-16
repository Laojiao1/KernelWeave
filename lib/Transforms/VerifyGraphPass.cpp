#include "KernelWeave/Dialect/KW/KWDialect.h"
#include "KernelWeave/Dialect/KW/KWOps.h"
#include "KernelWeave/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir::kw {
namespace {

bool isSupportedGraphTensor(Type type) {
	auto tensorType = llvm::dyn_cast<RankedTensorType>(type);
	if (!tensorType || !tensorType.hasStaticShape())
		return false;
	if (tensorType.getRank() < 1 || tensorType.getRank() > 4)
		return false;
	if (!tensorType.getElementType().isF32() && !tensorType.getElementType().isF16())
		return false;
	for (int64_t dim : tensorType.getShape()) {
		if (dim <= 0)
			return false;
	}
	return true;
}

struct VerifyGraphPass : public PassWrapper<VerifyGraphPass, OperationPass<ModuleOp>> {
	MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyGraphPass)

	StringRef getArgument() const final { return "kw-verify-graph"; }
	StringRef getDescription() const final {
		return "Verify that a module satisfies KernelWeave static graph constraints";
	}

	void runOnOperation() override {
		ModuleOp module = getOperation();
		bool hasEntryFunc = false;

		for (Operation &topOp : module.getBody()->getOperations()) {
			if (llvm::isa<WeightOp>(&topOp))
				continue;

			auto funcOp = llvm::dyn_cast<func::FuncOp>(&topOp);
			if (!funcOp) {
				topOp.emitOpError("unsupported top-level op in KernelWeave graph");
				signalPassFailure();
				return;
			}
			hasEntryFunc = true;

			// 校验函数签名：静态推理图只接受静态 f32/f16 有秩张量。
			FunctionType fnType = funcOp.getFunctionType();
			for (Type argType : fnType.getInputs()) {
				if (!isSupportedGraphTensor(argType)) {
					funcOp.emitOpError("unsupported input type ") << argType;
					signalPassFailure();
					return;
				}
			}
			for (Type resType : fnType.getResults()) {
				if (!isSupportedGraphTensor(resType)) {
					funcOp.emitOpError("unsupported result type ") << resType;
					signalPassFailure();
					return;
				}
			}

			if (funcOp.getBody().getBlocks().size() != 1) {
				funcOp.emitOpError("V1 graph function must have exactly one block");
				signalPassFailure();
				return;
			}

			// 校验函数体内只出现受支持算子集合（kw.* 与 func.return）。
			for (Operation &op : funcOp.getBody().front().getOperations()) {
				if (llvm::isa<func::ReturnOp>(&op))
					continue;
				if (op.getDialect() && op.getDialect()->getNamespace() == "kw")
					continue;
				op.emitOpError("op is outside supported KernelWeave graph op set");
				signalPassFailure();
				return;
			}
		}

		if (!hasEntryFunc) {
			module.emitOpError("module must contain at least one func.func");
			signalPassFailure();
		}
	}
};

} // namespace

void registerVerifyGraphPass() {
	PassRegistration<VerifyGraphPass>();
}

// std::unique_ptr<mlir::kw::VerifyGraphPass> createVerifyGraphPass() {
// 	return std::unique_ptr<VerifyGraphPass>();
// }

// void registerVerifyGraphPass() {
// 	mlir::registerPass([]() -> {
// 		return createVerifyGraphPass();
// 	});
// }

} // namespace mlir::kw
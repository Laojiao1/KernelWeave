#include "KernelWeave/Dialect/KW/KWDialect.h"
#include "KernelWeave/Transforms/Passes.h"
#include "KernelWeave/Dialect/KW/KWDialect.h"
#include "KernelWeave/Dialect/KWRT/KWRTDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

int main(int argc, char **argv) {
	mlir::DialectRegistry registry;
	registry.insert<
		mlir::arith::ArithDialect,
		mlir::func::FuncDialect,
		mlir::tensor::TensorDialect,
		mlir::LLVM::LLVMDialect,
		mlir::kw::KWDialect,
		mlir::kw_rt::KWRTDialect
    >();

	// 注册 MLIR 内置通用优化（配合 kw 的 Pure Trait 与 Symbol 接口生效）。
	mlir::registerCanonicalizerPass();
	mlir::registerCSEPass();
	mlir::registerSymbolDCEPass();

	// 显式注册自定义 Pass，确保链接器从 libKWTransforms.a 提取对应 .o 文件
	mlir::kw::registerVerifyGraphPass();
	mlir::kw::registerPrepackWeightsPass();
	mlir::kw::registerFuseBiasReluPass();
	mlir::kw::registerFuseBiasReluCastPass();
	mlir::kw::registerFuseSiluMulPass();
	mlir::kw::registerDispatchGemmPass();

	mlir::kw::registerLowerKWToKWRTPass();
	mlir::kw::registerPlanMemoryPass();
	mlir::kw::registerLowerKWRTToLLVMPass();

	return mlir::asMainReturnCode(
		mlir::MlirOptMain(argc, argv, "KernelWeave MLIR optimizer driver\n", registry));
}
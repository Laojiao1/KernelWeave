#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char** argv) {
    mlir::DialectRegistry registry;
    // V1.1 先登记标准基础方言，验证工具链解析、校验与打印主干；V1.2 起登记 kw / kw_rt 与自定义 Pass。
    registry.insert<
        mlir::arith::ArithDialect,
        mlir::func::FuncDialect,
        mlir::tensor::TensorDialect,
        mlir::LLVM::LLVMDialect
    >();

    return mlir::asMainReturnCode(
        mlir::MlirOptMain(argc, argv, "KernelWeave MLIR optimizer driver\n", registry));

}
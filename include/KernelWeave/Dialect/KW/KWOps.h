#ifndef KERNELWEAVE_DIALECT_KW_KWOPS_H
#define KERNELWEAVE_DIALECT_KW_KWOPS_H

#include "KernelWeave/Dialect/KW/KWDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"

#define GET_OP_CLASSES
#include "KernelWeave/Dialect/KW/KWOps.h.inc"

#endif // KERNELWEAVE_DIALECT_KW_KWOPS_H
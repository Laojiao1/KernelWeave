#ifndef KERNELWEAVE_DIALECT_KWRT_KWRTOPS_H
#define KERNELWEAVE_DIALECT_KWRT_KWRTOPS_H

#include "KernelWeave/Dialect/KWRT/KWRTDialect.h"
#include "KernelWeave/Dialect/KWRT/KWRTTypes.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"

#define GET_OP_CLASSES
#include "KernelWeave/Dialect/KWRT/KWRTOps.h.inc"

#endif // KERNELWEAVE_DIALECT_KWRT_KWRTOPS_H
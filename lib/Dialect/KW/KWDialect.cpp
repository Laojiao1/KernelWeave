#include "KernelWeave/Dialect/KW/KWDialect.h"
#include "KernelWeave/Dialect/KW/KWOps.h"

#include "KernelWeave/Dialect/KW/KWDialect.cpp.inc"

namespace mlir::kw {

void KWDialect::initialize() {
        addOperations<
        #define GET_OP_LIST
        #include "KernelWeave/Dialect/KW/KWOps.cpp.inc"
        >();
}

} // namespace mlir::kw
#include "KernelWeave/Dialect/KWRT/KWRTDialect.h"
#include "KernelWeave/Dialect/KWRT/KWRTOps.h"
#include "KernelWeave/Dialect/KWRT/KWRTTypes.h"
#include "mlir/IR/Builders.h"

#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

#include "KernelWeave/Dialect/KWRT/KWRTDialect.cpp.inc"

// 展开 3 个自定义 Type 的存储类、get() 与自动生成的 generatedTypeParser/Printer。
#define GET_TYPEDEF_CLASSES
#include "KernelWeave/Dialect/KWRT/KWRTTypes.cpp.inc"

namespace mlir::kw_rt {

void KWRTDialect::initialize() {
	// 必须先登记自定义类型，再登记依赖这些类型的操作。
	addTypes<
    #define GET_TYPEDEF_LIST
    #include "KernelWeave/Dialect/KWRT/KWRTTypes.cpp.inc"
	>();

	addOperations<
    #define GET_OP_LIST
    #include "KernelWeave/Dialect/KWRT/KWRTOps.cpp.inc"
	>();
}

} // namespace mlir::kw_rt
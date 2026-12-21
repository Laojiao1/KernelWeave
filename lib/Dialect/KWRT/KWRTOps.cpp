#include "KernelWeave/Dialect/KWRT/KWRTOps.h"
#include "mlir/IR/Builders.h"

#define GET_OP_CLASSES
#include "KernelWeave/Dialect/KWRT/KWRTOps.cpp.inc"

namespace mlir::kw_rt {

LogicalResult WorkspaceViewOp::verify() {
	const int64_t offset = getOffset();
	if (offset < 0)
		return emitOpError("workspace offset must be non-negative, got ") << offset;
	// CUDA 静态 Workspace 统一按 256B 切分，保证向量化访存与对齐假设不被破坏。
	if (offset % 256 != 0)
		return emitOpError("workspace offset must be 256-byte aligned, got ") << offset;

	RankedTensorType tensorTy = getResult().getType().getTensorType();
	if (!tensorTy || !tensorTy.hasStaticShape())
		return emitOpError("workspace_view result tensor must have static positive dimensions");
	for (int64_t dim : tensorTy.getShape()) {
		if (dim <= 0)
			return emitOpError("workspace_view result tensor must have static positive dimensions");
	}
	if (!tensorTy.getElementType().isF32() && !tensorTy.getElementType().isF16())
		return emitOpError("workspace_view only supports f32 or f16 element types");

	return success();
}

} // namespace mlir::kw_rt
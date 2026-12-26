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

LogicalResult ReshapeViewOp::verify() {
	RankedTensorType inType = getInput().getType().getTensorType();
	RankedTensorType resType = getResult().getType().getTensorType();
	if (!inType || !resType || !inType.hasStaticShape() || !resType.hasStaticShape())
		return emitOpError("reshape_view input and result must have static positive dimensions");
	for (int64_t dim : inType.getShape()) {
		if (dim <= 0)
			return emitOpError("reshape_view input and result must have static positive dimensions");
	}
	for (int64_t dim : resType.getShape()) {
		if (dim <= 0)
			return emitOpError("reshape_view input and result must have static positive dimensions");
	}
	if (inType.getRank() < 1 || inType.getRank() > 4 ||
		resType.getRank() < 1 || resType.getRank() > 4)
		return emitOpError("rank must be between 1 and 4 to match KwTensorDesc ABI");
	if ((!inType.getElementType().isF32() && !inType.getElementType().isF16()) ||
		(!resType.getElementType().isF32() && !resType.getElementType().isF16()))
		return emitOpError("reshape_view only supports f32 or f16 element types");
	if (inType.getElementType() != resType.getElementType())
		return emitOpError("input and result element types must match");
	if (inType.getNumElements() != resType.getNumElements())
		return emitOpError("result element count ") << resType.getNumElements()
			<< " does not match input element count " << inType.getNumElements();
	return success();
}

LogicalResult TransposeOp::verify() {
	RankedTensorType inType = getInput().getType().getTensorType();
	RankedTensorType dstType = getDst().getType().getTensorType();
	if (!inType || !dstType || !inType.hasStaticShape() || !dstType.hasStaticShape())
		return emitOpError("transpose input and dst must have static positive dimensions");
	for (int64_t dim : inType.getShape()) {
		if (dim <= 0)
			return emitOpError("transpose input and dst must have static positive dimensions");
	}
	for (int64_t dim : dstType.getShape()) {
		if (dim <= 0)
			return emitOpError("transpose input and dst must have static positive dimensions");
	}
	const int64_t rank = inType.getRank();
	if (rank < 2 || rank > 4 || dstType.getRank() != rank)
		return emitOpError("transpose requires matching 2D-4D input and dst tensors");
	if ((!inType.getElementType().isF32() && !inType.getElementType().isF16()) ||
		inType.getElementType() != dstType.getElementType())
		return emitOpError("transpose only supports matching f32 or f16 element types");

	ArrayRef<int64_t> perm = getPerm();
	if (static_cast<int64_t>(perm.size()) != rank)
		return emitOpError("perm length must match tensor rank");
	bool seen[4] = {false, false, false, false};
	for (int64_t i = 0; i < rank; ++i) {
		const int64_t axis = perm[i];
		if (axis < 0 || axis >= rank || seen[axis])
			return emitOpError("perm must be a valid permutation of [0, ") << rank << ")";
		seen[axis] = true;
		if (dstType.getDimSize(i) != inType.getDimSize(axis))
			return emitOpError("dst shape must be transposed input shape");
	}
	return success();
}

} // namespace mlir::kw_rt
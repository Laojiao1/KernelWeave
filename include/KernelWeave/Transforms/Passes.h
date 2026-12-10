#ifndef KERNELWEAVE_TRANSFORMS_PASSES_H
#define KERNELWEAVE_TRANSFORMS_PASSES_H

namespace mlir::kw {

void registerVerifyGraphPass();
void registerDispatchGemmPass();

} // namespace mlir::kw

#endif // KERNELWEAVE_TRANSFORMS_PASSES_H
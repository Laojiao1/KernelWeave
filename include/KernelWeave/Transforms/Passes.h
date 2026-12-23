#ifndef KERNELWEAVE_TRANSFORMS_PASSES_H
#define KERNELWEAVE_TRANSFORMS_PASSES_H

namespace mlir::kw {

void registerVerifyGraphPass();
void registerPrepackWeightsPass();
void registerFuseBiasReluPass();
void registerFuseBiasReluCastPass();
void registerFuseSiluMulPass();
void registerDispatchGemmPass();
void registerLowerKWToKWRTPass();
void registerPlanMemoryPass();
void registerLowerKWRTToLLVMPass();

} // namespace mlir::kw

#endif // KERNELWEAVE_TRANSFORMS_PASSES_H
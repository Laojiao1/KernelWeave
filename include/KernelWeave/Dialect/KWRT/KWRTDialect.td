#ifndef KERNELWEAVE_DIALECT_KWRT_KWRTDIALECT_TD
#define KERNELWEAVE_DIALECT_KWRT_KWRTDIALECT_TD

include "mlir/IR/OpBase.td"

def KWRT_Dialect : Dialect {
    let name = "kw_rt";
    let summary = "KernelWeave runtime dialect with explicit device buffers and stream";
    let description = [{
		Mid-level runtime dialect representing explicit GPU device buffer
		lifetimes and destination-passing-style calls bound to backend kernels.
	}];
    let cppNamespace = "::mlir::kw_rt";

    // 开启默认类型解析/打印器，让 TableGen 自动生成 parseType / printType 分发代码
    let useDefaultTypePrinterParser = 1;
}

class KWRT_Op<string mnemonic, list<Trait> traits = []> : Op<KWRT_Dialect, mnemonic, traits>;

#endif // KERNELWEAVE_DIALECT_KWRT_KWRTDIALECT_TD
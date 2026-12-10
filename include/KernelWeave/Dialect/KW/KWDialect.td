#ifndef KERNELWEAVE_DIALECT_KW_KWDIALECT_TD
#define KERNELWEAVE_DIALECT_KW_KWDIALECT_TD

include "mlir/IR/OpBase.td"

def KW_Dialect : Dialect {
	let name = "kw";
	let summary = "KernelWeave high-level static inference graph dialect";
	let description = [{
		Value-semantics graph dialect preserving structured ML operators and
		symbolic external weight references for layout optimization and dispatch.
	}];
	let cppNamespace = "::mlir::kw";
}

// 统一封装 kw 方言操作基类，减少重复声明。
class KW_Op<string mnemonic, list<Trait> traits = []> : Op<KW_Dialect, mnemonic, traits>;

#endif // KERNELWEAVE_DIALECT_KW_KWDIALECT_TD
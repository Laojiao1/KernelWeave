// RUN: %not %kw_opt %s --split-input-file --kw-plan-memory=mode=bad 2>&1 | %filecheck %s --check-prefix=BADMODE
// RUN: %kw_opt %s --split-input-file --kw-plan-memory=mode=reuse --verify-diagnostics

// BADMODE: unsupported plan-memory mode 'bad'

// 负例 1：缺少 !kw_rt.workspace 参数（仍是 V2 的旧 4 参数签名）
module {
	// expected-error @+1 {{expected !kw_rt.workspace argument at position N-2}}
	func.func @missing_ws(%x: !kw_rt.buffer<tensor<16x16xf32>>, %out: !kw_rt.buffer<tensor<16x16xf32>>, %wt: !kw_rt.weight_table, %st: !kw_rt.stream) -> i32 {
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}

// -----

// 负例 2：多基本块函数
module {
	// expected-error @+1 {{kw-plan-memory requires a single-block function}}
	func.func @multi_block(%x: !kw_rt.buffer<tensor<16x16xf32>>, %out: !kw_rt.buffer<tensor<16x16xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> i32 {
		llvm.br ^bb1
	^bb1:
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}

// -----

// 负例 3：直接 return 已分配的中间缓冲（逃逸到函数外部）
module {
	func.func @return_alloc(%x: !kw_rt.buffer<tensor<16x16xf32>>, %out: !kw_rt.buffer<tensor<16x16xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> !kw_rt.buffer<tensor<16x16xf32>> {
		// expected-error @+1 {{allocated buffer cannot be returned directly}}
		%a = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<16x16xf32>>
		return %a : !kw_rt.buffer<tensor<16x16xf32>>
	}
}
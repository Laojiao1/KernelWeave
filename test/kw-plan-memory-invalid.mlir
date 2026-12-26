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


// -----

// 负例 4：通过 reshape_view 间接 return 已分配的中间缓冲（逃逸到函数外部）
module {
	func.func @return_reshape_alias(%x: !kw_rt.buffer<tensor<2x16x64xf32>>, %out: !kw_rt.buffer<tensor<32x64xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> !kw_rt.buffer<tensor<32x64xf32>> {
		// expected-error @+1 {{allocated buffer cannot be returned directly}}
		%a = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<2x16x64xf32>>
		%v1 = kw_rt.reshape_view %a : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<2x16x2x32xf32>>
		%v2 = kw_rt.reshape_view %v1 : (!kw_rt.buffer<tensor<2x16x2x32xf32>>) -> <tensor<32x64xf32>>
		return %v2 : !kw_rt.buffer<tensor<32x64xf32>>
	}
}

// -----

// 负例 5：禁止直接 dealloc reshape_view 派生别名
module {
	func.func @dealloc_reshape_alias(%x: !kw_rt.buffer<tensor<2x16x64xf32>>, %out: !kw_rt.buffer<tensor<32x64xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> i32 {
		%a = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<2x16x64xf32>>
		%v = kw_rt.reshape_view %a : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<32x64xf32>>
		// expected-error @+1 {{cannot dealloc a reshape_view alias directly}}
		kw_rt.dealloc %v, %st : (<tensor<32x64xf32>>, !kw_rt.stream)
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}

// -----

// 负例 6：未知产缓冲消费者（非 reshape_view）仍必须 Fail-Fast 拒绝
module {
	func.func private @unknown_view(%in: !kw_rt.buffer<tensor<32x64xf32>>) -> !kw_rt.buffer<tensor<32x64xf32>>

	func.func @unknown_buffer_producer(%x: !kw_rt.buffer<tensor<2x16x64xf32>>, %out: !kw_rt.buffer<tensor<32x64xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> i32 {
		%a = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<2x16x64xf32>>
		%v = kw_rt.reshape_view %a : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<32x64xf32>>
		// expected-error @+1 {{buffer-producing consumer (potential alias/view) is not supported by kw-plan-memory}}
		%u = func.call @unknown_view(%v) : (!kw_rt.buffer<tensor<32x64xf32>>) -> !kw_rt.buffer<tensor<32x64xf32>>
		kw_rt.relu %u, %out, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		%c0 = arith.constant 0 : i32
		kw_rt.dealloc %a, %st : (<tensor<2x16x64xf32>>, !kw_rt.stream)
		return %c0 : i32
	}
}
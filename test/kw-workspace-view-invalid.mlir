// RUN: %kw_opt %s --split-input-file --verify-diagnostics

// 负例 1：负数字节偏移
module {
	func.func @neg_offset(%ws: !kw_rt.workspace) -> i32 {
		// expected-error @+1 {{workspace offset must be non-negative, got -256}}
		%b = kw_rt.workspace_view %ws {offset = -256 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf32>>
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}

// -----

// 负例 2：未按 256 字节对齐
module {
	func.func @unaligned_offset(%ws: !kw_rt.workspace) -> i32 {
		// expected-error @+1 {{workspace offset must be 256-byte aligned, got 128}}
		%b = kw_rt.workspace_view %ws {offset = 128 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf32>>
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}

// -----

// 负例 3：包含动态维度 '?'
module {
	func.func @dynamic_shape(%ws: !kw_rt.workspace) -> i32 {
		// expected-error @+1 {{workspace_view result tensor must have static positive dimensions}}
		%b = kw_rt.workspace_view %ws {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<?x256xf32>>
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}

// -----

// 负例 4：不支持的元素类型 i32
module {
	func.func @bad_dtype(%ws: !kw_rt.workspace) -> i32 {
		// expected-error @+1 {{workspace_view only supports f32 or f16 element types}}
		%b = kw_rt.workspace_view %ws {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<128x256xi32>>
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}
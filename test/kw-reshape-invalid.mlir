// RUN: %kw_opt %s --split-input-file --verify-diagnostics

// 负例 1：kw.reshape 元素总数不匹配
module {
	func.func @kw_reshape_numel_mismatch(%x: tensor<2x17x64xf16>) -> tensor<34x63xf16> {
		// expected-error @+1 {{result element count 2142 does not match input element count 2176}}
		%y = kw.reshape %x : tensor<2x17x64xf16> -> tensor<34x63xf16>
		return %y : tensor<34x63xf16>
	}
}

// -----

// 负例 2：kw.reshape 元素类型不匹配
module {
	func.func @kw_reshape_dtype_mismatch(%x: tensor<2x17x64xf16>) -> tensor<34x64xf32> {
		// expected-error @+1 {{input and result element types must match}}
		%y = kw.reshape %x : tensor<2x17x64xf16> -> tensor<34x64xf32>
		return %y : tensor<34x64xf32>
	}
}

// -----

// 负例 3：kw.reshape 拒绝动态维度 '?'
module {
	func.func @kw_reshape_dynamic(%x: tensor<2x17x64xf16>) -> tensor<?x64xf16> {
		// expected-error @+1 {{input and result must have static positive dimensions}}
		%y = kw.reshape %x : tensor<2x17x64xf16> -> tensor<?x64xf16>
		return %y : tensor<?x64xf16>
	}
}

// -----

// 负例 4：kw.reshape 拒绝超过 4 维（对齐 KwTensorDesc.sizes[4]）
module {
	func.func @kw_reshape_rank5(%x: tensor<2x17x64xf16>) -> tensor<1x2x17x2x32xf16> {
		// expected-error @+1 {{rank must be between 1 and 4}}
		%y = kw.reshape %x : tensor<2x17x64xf16> -> tensor<1x2x17x2x32xf16>
		return %y : tensor<1x2x17x2x32xf16>
	}
}

// -----

// 负例 5：kw_rt.reshape_view 元素总数不匹配
module {
	func.func @kw_rt_reshape_numel_mismatch(%x: !kw_rt.buffer<tensor<2x17x64xf16>>) -> i32 {
		// expected-error @+1 {{result element count 2142 does not match input element count 2176}}
		%y = kw_rt.reshape_view %x : (<tensor<2x17x64xf16>>) -> <tensor<34x63xf16>>
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}

// -----

// 负例 6：kw_rt.reshape_view 元素类型不匹配
module {
	func.func @kw_rt_reshape_dtype_mismatch(%x: !kw_rt.buffer<tensor<2x17x64xf16>>) -> i32 {
		// expected-error @+1 {{input and result element types must match}}
		%y = kw_rt.reshape_view %x : (<tensor<2x17x64xf16>>) -> <tensor<34x64xf32>>
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}

// -----

// 负例 7：kw_rt.reshape_view 拒绝暂不支持的 i32 元素类型
module {
	func.func @kw_rt_reshape_bad_dtype(%x: !kw_rt.buffer<tensor<2x17x64xi32>>) -> i32 {
		// expected-error @+1 {{reshape_view only supports f32 or f16 element types}}
		%y = kw_rt.reshape_view %x : (<tensor<2x17x64xi32>>) -> <tensor<34x64xi32>>
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}

// -----

// 负例 8：kw_rt.reshape_view 拒绝超过 4 维
module {
	func.func @kw_rt_reshape_rank5(%x: !kw_rt.buffer<tensor<2x17x64xf16>>) -> i32 {
		// expected-error @+1 {{rank must be between 1 and 4}}
		%y = kw_rt.reshape_view %x : (<tensor<2x17x64xf16>>) -> <tensor<1x2x17x2x32xf16>>
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}
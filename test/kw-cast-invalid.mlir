// RUN: %kw_opt %s --split-input-file --verify-diagnostics

// 负例 1：cast 输出形状与输入不匹配
module {
	func.func @cast_shape_mismatch(%x: tensor<4x8xf32>) -> tensor<8x4xf16> {
		// expected-error @+1 {{result shape must match input shape}}
		%y = kw.cast %x : tensor<4x8xf32> -> tensor<8x4xf16>
		return %y : tensor<8x4xf16>
	}
}

// -----

// 负例 2：超过 4 维的张量被拒绝（与 KwTensorDesc.sizes[4] 对齐）
module {
	func.func @cast_rank5(%x: tensor<1x2x3x4x5xf32>) -> tensor<1x2x3x4x5xf16> {
		// expected-error @+1 {{rank must be between 1 and 4}}
		%y = kw.cast %x : tensor<1x2x3x4x5xf32> -> tensor<1x2x3x4x5xf16>
		return %y : tensor<1x2x3x4x5xf16>
	}
}
// RUN: %kw_opt %s --split-input-file --verify-diagnostics

// 负例 1：kw.silu 输入输出类型不一致
module {
	func.func @silu_dtype_mismatch(%x: tensor<16x64xf16>) -> tensor<16x64xf32> {
		// expected-error @+1 {{result type must match input type}}
		%y = kw.silu %x : tensor<16x64xf16> -> tensor<16x64xf32>
		return %y : tensor<16x64xf32>
	}
}

// -----

// 负例 2：kw.mul 拒绝隐式广播（shape 不一致）
module {
	func.func @mul_broadcast(%a: tensor<16x64xf32>, %b: tensor<64xf32>) -> tensor<16x64xf32> {
		// expected-error @+1 {{operands and result must have identical shape and element type}}
		%y = kw.mul %a, %b : (tensor<16x64xf32>, tensor<64xf32>) -> tensor<16x64xf32>
		return %y : tensor<16x64xf32>
	}
}

// -----

// 负例 3：kw.add 拒绝混精度输入（f16 与 f32）
module {
	func.func @add_mixed_dtype(%a: tensor<16x64xf16>, %b: tensor<16x64xf32>) -> tensor<16x64xf32> {
		// expected-error @+1 {{operands and result must have identical shape and element type}}
		%y = kw.add %a, %b : (tensor<16x64xf16>, tensor<16x64xf32>) -> tensor<16x64xf32>
		return %y : tensor<16x64xf32>
	}
}

// -----

// 负例 4：kw.silu_mul 拒绝混精度输入
module {
	func.func @silu_mul_mixed_dtype(%g: tensor<16x64xf16>, %u: tensor<16x64xf32>) -> tensor<16x64xf16> {
		// expected-error @+1 {{operands and result must have identical shape and element type}}
		%y = kw.silu_mul %g, %u : (tensor<16x64xf16>, tensor<16x64xf32>) -> tensor<16x64xf16>
		return %y : tensor<16x64xf16>
	}
}

// -----

// 负例 5：kw.softmax 拒绝 3D 张量
module {
	func.func @softmax_3d(%x: tensor<2x16x64xf32>) -> tensor<2x16x64xf32> {
		// expected-error @+1 {{expected 2D input and result for last-dim softmax}}
		%y = kw.softmax %x : tensor<2x16x64xf32> -> tensor<2x16x64xf32>
		return %y : tensor<2x16x64xf32>
	}
}

// -----

// 负例 6：kw.softmax 输入输出类型不一致
module {
	func.func @softmax_dtype_mismatch(%x: tensor<16x64xf16>) -> tensor<16x64xf32> {
		// expected-error @+1 {{result type must match input type}}
		%y = kw.softmax %x : tensor<16x64xf16> -> tensor<16x64xf32>
		return %y : tensor<16x64xf32>
	}
}
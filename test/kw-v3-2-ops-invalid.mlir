// RUN: %kw_opt %s --split-input-file --verify-diagnostics

// 负例 1：kw.silu 暂不支持 f16
module {
	func.func @silu_f16(%x: tensor<16x64xf16>) -> tensor<16x64xf16> {
		// expected-error @+1 {{currently only supports f32 tensors}}
		%y = kw.silu %x : tensor<16x64xf16> -> tensor<16x64xf16>
		return %y : tensor<16x64xf16>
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

// 负例 3：kw.add 暂不支持 f16（残差分支需先显式 kw.cast 升精度）
module {
	func.func @add_f16(%a: tensor<16x64xf16>, %b: tensor<16x64xf16>) -> tensor<16x64xf16> {
		// expected-error @+1 {{currently only supports f32 tensors}}
		%y = kw.add %a, %b : (tensor<16x64xf16>, tensor<16x64xf16>) -> tensor<16x64xf16>
		return %y : tensor<16x64xf16>
	}
}

// -----

// 负例 4：kw.softmax 拒绝 3D 张量
module {
	func.func @softmax_3d(%x: tensor<2x16x64xf32>) -> tensor<2x16x64xf32> {
		// expected-error @+1 {{expected 2D input and result for last-dim softmax}}
		%y = kw.softmax %x : tensor<2x16x64xf32> -> tensor<2x16x64xf32>
		return %y : tensor<2x16x64xf32>
	}
}

// -----

// 负例 5：kw.softmax 输入输出类型不一致
module {
	func.func @softmax_dtype_mismatch(%x: tensor<16x64xf16>) -> tensor<16x64xf32> {
		// expected-error @+1 {{result type must match input type}}
		%y = kw.softmax %x : tensor<16x64xf16> -> tensor<16x64xf32>
		return %y : tensor<16x64xf32>
	}
}
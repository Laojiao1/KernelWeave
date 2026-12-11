// RUN: %kw_opt %s --kw-lower-to-rt --verify-diagnostics

module {
	func.func @unsupported_runtime_transpose(%x: tensor<4x8xf32>) -> tensor<8x4xf32> {
		// expected-error @+1 {{failed to legalize operation 'kw.transpose'}}
		%y = kw.transpose %x : tensor<4x8xf32> -> tensor<8x4xf32>
		return %y : tensor<8x4xf32>
	}
}
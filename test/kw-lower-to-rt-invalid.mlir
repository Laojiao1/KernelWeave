// RUN: %kw_opt %s --kw-lower-to-rt --verify-diagnostics

module {
	func.func @unsupported_runtime_op() -> tensor<4x8xf32> {
		// expected-error @+1 {{failed to legalize operation 'tensor.empty'}}
		%y = tensor.empty() : tensor<4x8xf32>
		return %y : tensor<4x8xf32>
	}
}
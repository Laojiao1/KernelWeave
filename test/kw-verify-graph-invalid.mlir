// RUN: %kw_opt %s --kw-verify-graph --verify-diagnostics

module {
	func.func @reject_unsupported_op(%x: tensor<4x4xf32>) -> tensor<4x4xf32> {
		// expected-error @+1 {{op is outside supported KernelWeave graph op set}}
		%y = arith.addf %x, %x : tensor<4x4xf32>
		return %y : tensor<4x4xf32>
	}
}
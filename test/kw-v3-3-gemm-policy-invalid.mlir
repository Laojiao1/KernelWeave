// RUN: %not %kw_opt %s --kw-dispatch-gemm="gemm-policy=bogus" 2>&1 | %filecheck %s --check-prefix=BADPOLICY
// RUN: %not %kw_opt %s --kw-prepack-weights="gemm-policy=power-util gemm-util-alpha=-0.5" 2>&1 | %filecheck %s --check-prefix=BADALPHA

// BADPOLICY: unsupported gemm-policy 'bogus'
// BADALPHA: gemm-util-alpha must be a finite non-negative number

module {
	func.func @dummy(%a: tensor<16x16xf16>, %b: tensor<16x16xf16>) -> tensor<16x16xf32> {
		%c = kw.matmul %a, %b : (tensor<16x16xf16>, tensor<16x16xf16>) -> tensor<16x16xf32>
		return %c : tensor<16x16xf32>
	}
}
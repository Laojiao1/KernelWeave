// RUN: %kw_opt %s --kw-verify-graph --kw-prepack-weights="gemm-policy=work" --canonicalize --symbol-dce --kw-dispatch-gemm="gemm-policy=work" | %filecheck %s --check-prefix=WORK
// RUN: %kw_opt %s --kw-verify-graph --kw-prepack-weights="gemm-policy=linear-util" --canonicalize --symbol-dce --kw-dispatch-gemm="gemm-policy=linear-util" | %filecheck %s --check-prefix=LINEAR
// RUN: %kw_opt %s --kw-verify-graph --kw-prepack-weights="gemm-policy=power-util gemm-util-alpha=0.5" --canonicalize --symbol-dce --kw-dispatch-gemm="gemm-policy=power-util gemm-util-alpha=0.5" | %filecheck %s --check-prefix=POWER
// RUN: %kw_opt %s --kw-verify-graph --kw-prepack-weights="gemm-policy=power-util gemm-util-alpha=0.0" --canonicalize --symbol-dce --kw-dispatch-gemm="gemm-policy=power-util gemm-util-alpha=0.0" | %filecheck %s --check-prefix=ALPHA0

// WORK-LABEL: module {
// WORK-DAG: kw.weight @w_odd_kn
// WORK-DAG: kw.weight @w_dec_kn
// WORK-DAG: kw.weight @w_tail_kn
// WORK-NOT: kw.weight @w_odd :
// WORK-NOT: kw.weight @w_dec :
// WORK-NOT: kw.weight @w_tail :
// WORK-LABEL: func.func @mlp_odd_layer1
// WORK: candidate = "wmma_64_general"
// WORK-LABEL: func.func @decode_m1
// WORK: candidate = "wmma_64_general"
// WORK-LABEL: func.func @odd_tail
// WORK: candidate = "wmma_64_general"

// LINEAR-LABEL: module {
// LINEAR-DAG: kw.weight @w_odd :
// LINEAR-DAG: kw.weight @w_dec :
// LINEAR-DAG: kw.weight @w_tail_kn
// LINEAR-NOT: @w_odd_kn
// LINEAR-NOT: @w_dec_kn
// LINEAR-LABEL: func.func @mlp_odd_layer1
// LINEAR: candidate = "tiled", transpose_b = true
// LINEAR-LABEL: func.func @decode_m1
// LINEAR: candidate = "tiled", transpose_b = true
// LINEAR-LABEL: func.func @odd_tail
// LINEAR: candidate = "wmma_64_general"

// POWER-LABEL: module {
// POWER-DAG: kw.weight @w_odd :
// POWER-DAG: kw.weight @w_dec_kn
// POWER-DAG: kw.weight @w_tail_kn
// POWER-NOT: @w_odd_kn
// POWER-NOT: kw.weight @w_dec :
// POWER-NOT: kw.weight @w_tail :
// POWER-LABEL: func.func @mlp_odd_layer1
// POWER: candidate = "tiled", transpose_b = true
// POWER-LABEL: func.func @decode_m1
// POWER: candidate = "wmma_64_general"
// POWER-LABEL: func.func @odd_tail
// POWER: candidate = "wmma_64_general"

// ALPHA0-LABEL: module {
// ALPHA0-DAG: kw.weight @w_odd_kn
// ALPHA0-DAG: kw.weight @w_dec_kn
// ALPHA0-DAG: kw.weight @w_tail_kn
// ALPHA0-LABEL: func.func @mlp_odd_layer1
// ALPHA0: candidate = "wmma_64_general"
// ALPHA0-LABEL: func.func @decode_m1
// ALPHA0: candidate = "wmma_64_general"
// ALPHA0-LABEL: func.func @odd_tail
// ALPHA0: candidate = "wmma_64_general"

module {
	kw.weight @w_odd  : tensor<259x131xf16>   {layout = "NK", source = "w_odd",  transform = "none"}
	kw.weight @w_dec  : tensor<4096x4096xf16> {layout = "NK", source = "w_dec",  transform = "none"}
	kw.weight @w_tail : tensor<259x137xf16>   {layout = "NK", source = "w_tail", transform = "none"}

	func.func @mlp_odd_layer1(%x: tensor<37x131xf16>) -> tensor<37x259xf32> {
		%w = kw.get_weight @w_odd : tensor<259x131xf16>
		%y = kw.matmul %x, %w {transpose_b = true} : (tensor<37x131xf16>, tensor<259x131xf16>) -> tensor<37x259xf32>
		return %y : tensor<37x259xf32>
	}

	func.func @decode_m1(%x: tensor<1x4096xf16>) -> tensor<1x4096xf32> {
		%w = kw.get_weight @w_dec : tensor<4096x4096xf16>
		%y = kw.matmul %x, %w {transpose_b = true} : (tensor<1x4096xf16>, tensor<4096x4096xf16>) -> tensor<1x4096xf32>
		return %y : tensor<1x4096xf32>
	}

	func.func @odd_tail(%x: tensor<131x137xf16>) -> tensor<131x259xf32> {
		%w = kw.get_weight @w_tail : tensor<259x137xf16>
		%y = kw.matmul %x, %w {transpose_b = true} : (tensor<131x137xf16>, tensor<259x137xf16>) -> tensor<131x259xf32>
		return %y : tensor<131x259xf32>
	}
}
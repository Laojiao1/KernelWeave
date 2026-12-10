// RUN: %kw_opt %s --kw-verify-graph --kw-dispatch-gemm | %filecheck %s --check-prefix=DEFAULT
// RUN: %kw_opt %s --kw-verify-graph --kw-dispatch-gemm="min-wmma-work=100000" | %filecheck %s --check-prefix=LOWTHRESH

module {
	// 1. FP32 走 tiled
	// DEFAULT-LABEL: func.func @fp32_case
	// DEFAULT: kw.matmul {{.*}} {candidate = "tiled", transpose_b = true}
	func.func @fp32_case(%a: tensor<512x512xf32>, %b: tensor<512x512xf32>) -> tensor<512x512xf32> {
		%c = kw.matmul %a, %b {transpose_b = true} : (tensor<512x512xf32>, tensor<512x512xf32>) -> tensor<512x512xf32>
		return %c : tensor<512x512xf32>
	}

	// 2. FP16 tiny_64：默认 <1M 走 tiled；覆盖阈值后切到 wmma_64_aligned
	// DEFAULT-LABEL: func.func @fp16_tiny_64
	// DEFAULT: kw.matmul {{.*}} {candidate = "tiled"}
	// LOWTHRESH-LABEL: func.func @fp16_tiny_64
	// LOWTHRESH: kw.matmul {{.*}} {candidate = "wmma_64_aligned"}
	func.func @fp16_tiny_64(%a: tensor<64x64xf16>, %b: tensor<64x64xf16>) -> tensor<64x64xf32> {
		%c = kw.matmul %a, %b : (tensor<64x64xf16>, tensor<64x64xf16>) -> tensor<64x64xf32>
		return %c : tensor<64x64xf32>
	}

	// 3. FP16 square_512：默认走 wmma_64_aligned
	// DEFAULT-LABEL: func.func @fp16_square_512
	// DEFAULT: kw.matmul {{.*}} {candidate = "wmma_64_aligned"}
	func.func @fp16_square_512(%a: tensor<512x512xf16>, %b: tensor<512x512xf16>) -> tensor<512x512xf32> {
		%c = kw.matmul %a, %b : (tensor<512x512xf16>, tensor<512x512xf16>) -> tensor<512x512xf32>
		return %c : tensor<512x512xf32>
	}

	// 4. FP16 odd_tail：默认走 wmma_64_general
	// DEFAULT-LABEL: func.func @fp16_odd_tail
	// DEFAULT: kw.matmul {{.*}} {candidate = "wmma_64_general"}
	func.func @fp16_odd_tail(%a: tensor<131x137xf16>, %b: tensor<137x259xf16>) -> tensor<131x259xf32> {
		%c = kw.matmul %a, %b : (tensor<131x137xf16>, tensor<137x259xf16>) -> tensor<131x259xf32>
		return %c : tensor<131x259xf32>
	}

	// 5. FP16 square_2048：默认走 wmma_128_aligned
	// DEFAULT-LABEL: func.func @fp16_square_2048
	// DEFAULT: kw.matmul {{.*}} {candidate = "wmma_128_aligned"}
	func.func @fp16_square_2048(%a: tensor<2048x2048xf16>, %b: tensor<2048x2048xf16>) -> tensor<2048x2048xf32> {
		%c = kw.matmul %a, %b : (tensor<2048x2048xf16>, tensor<2048x2048xf16>) -> tensor<2048x2048xf32>
		return %c : tensor<2048x2048xf32>
	}
}
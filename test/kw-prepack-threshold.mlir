// RUN: %kw_opt %s --kw-verify-graph --kw-prepack-weights --canonicalize --symbol-dce --kw-dispatch-gemm | %filecheck %s --check-prefix=DEFAULT
// RUN: %kw_opt %s --kw-verify-graph --kw-prepack-weights="min-wmma-work=131072" --canonicalize --symbol-dce --kw-dispatch-gemm="min-wmma-work=131072" | %filecheck %s --check-prefix=LOWTHRESH

// tiny_64: M*N*K = 64*64*64 = 262,144
// 默认阈值 1,048,576：跳过预打包，保留 @w_tiny，分发为 tiled
// 覆盖阈值 131,072：触发预打包生成 @w_tiny_kn，清理旧 @w_tiny，同步分发为 wmma_64_aligned
module {
	// DEFAULT: kw.weight @w_tiny : tensor<64x64xf16>
	// DEFAULT-NOT: @w_tiny_kn
	// DEFAULT-LABEL: func.func @tiny_64_case
	// DEFAULT: kw.matmul {{.*}} {candidate = "tiled", transpose_b = true}

	// LOWTHRESH-NOT: kw.weight @w_tiny :
	// LOWTHRESH: kw.weight @w_tiny_kn : tensor<64x64xf16> {layout = "KN", source = "w_tiny", transform = "transpose_2d"}
	// LOWTHRESH-LABEL: func.func @tiny_64_case
	// LOWTHRESH: %[[W:.*]] = kw.get_weight @w_tiny_kn : tensor<64x64xf16>
	// LOWTHRESH: kw.matmul %arg0, %[[W]] {candidate = "wmma_64_aligned"}
	kw.weight @w_tiny : tensor<64x64xf16> {layout = "NK", source = "w_tiny", transform = "none"}

	func.func @tiny_64_case(%x: tensor<64x64xf16>) -> tensor<64x64xf32> {
		%w = kw.get_weight @w_tiny : tensor<64x64xf16>
		%y = kw.matmul %x, %w {transpose_b = true} : (tensor<64x64xf16>, tensor<64x64xf16>) -> tensor<64x64xf32>
		return %y : tensor<64x64xf32>
	}
}
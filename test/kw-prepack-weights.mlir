// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-prepack-weights --canonicalize --symbol-dce --kw-dispatch-gemm | %filecheck %s

// 场景 1：达标 FP16 两层 MLP 自动预打包，旧 NK 权重被 --symbol-dce 清理，两处 MatMul 均命中 wmma_64_aligned
module {
	// CHECK-LABEL: module {
	// CHECK-NOT: kw.weight @w1 :
	// CHECK: kw.weight @w1_kn : tensor<128x256xf16> {layout = "KN", source = "w1", transform = "transpose_2d"}
	// CHECK-NOT: kw.weight @w2 :
	// CHECK: kw.weight @w2_kn : tensor<256x64xf16> {layout = "KN", source = "w2", transform = "transpose_2d"}
	// CHECK-NOT: kw.weight @w1 :
	// CHECK-NOT: kw.weight @w2 :
	// CHECK-LABEL: func.func @mlp_fp16_auto_prepack
	// CHECK: %[[W1:.*]] = kw.get_weight @w1_kn : tensor<128x256xf16>
	// CHECK: kw.matmul %arg0, %[[W1]] {candidate = "wmma_64_aligned"} : (tensor<128x128xf16>, tensor<128x256xf16>) -> tensor<128x256xf32>
	// CHECK: %[[W2:.*]] = kw.get_weight @w2_kn : tensor<256x64xf16>
	// CHECK: kw.matmul {{.*}}, %[[W2]] {candidate = "wmma_64_aligned"} : (tensor<128x256xf16>, tensor<256x64xf16>) -> tensor<128x64xf32>
	kw.weight @w1 : tensor<256x128xf16> {layout = "NK", source = "w1", transform = "none"}
	kw.weight @b1 : tensor<256xf32> {layout = "1D", source = "b1", transform = "none"}
	kw.weight @w2 : tensor<64x256xf16> {layout = "NK", source = "w2", transform = "none"}
	kw.weight @b2 : tensor<64xf32> {layout = "1D", source = "b2", transform = "none"}

	func.func @mlp_fp16_auto_prepack(%x: tensor<128x128xf16>) -> tensor<128x64xf32> {
		%w1 = kw.get_weight @w1 : tensor<256x128xf16>
		%b1 = kw.get_weight @b1 : tensor<256xf32>
		%h1 = kw.matmul %x, %w1 {transpose_b = true} : (tensor<128x128xf16>, tensor<256x128xf16>) -> tensor<128x256xf32>
		%h2 = kw.bias_add %h1, %b1 : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
		%h3 = kw.relu %h2 : tensor<128x256xf32> -> tensor<128x256xf32>
		%h3_f16 = kw.cast %h3 : tensor<128x256xf32> -> tensor<128x256xf16>
		%w2 = kw.get_weight @w2 : tensor<64x256xf16>
		%b2 = kw.get_weight @b2 : tensor<64xf32>
		%y1 = kw.matmul %h3_f16, %w2 {transpose_b = true} : (tensor<128x256xf16>, tensor<64x256xf16>) -> tensor<128x64xf32>
		%y2 = kw.bias_add %y1, %b2 : (tensor<128x64xf32>, tensor<64xf32>) -> tensor<128x64xf32>
		return %y2 : tensor<128x64xf32>
	}
}

// -----

// 场景 2：共享权重局部改写——两个达标消费者复用同一个 @ws_kn，一个不达标消费者保留原 @ws
module {
	// CHECK-LABEL: module {
	// CHECK: kw.weight @ws : tensor<256x128xf16>
	// CHECK: kw.weight @ws_kn : tensor<128x256xf16> {layout = "KN", source = "ws", transform = "transpose_2d"}
	// CHECK-NOT: kw.weight @ws_kn_1
	// CHECK-LABEL: func.func @shared_weight_partial_prepack
	// CHECK: %[[W_NK:.*]] = kw.get_weight @ws : tensor<256x128xf16>
	// CHECK: %[[W_KN:.*]] = kw.get_weight @ws_kn : tensor<128x256xf16>
	// CHECK-NOT: kw.get_weight @ws_kn
	// CHECK: kw.matmul %arg0, %[[W_KN]] {candidate = "wmma_64_aligned"}
	// CHECK: kw.matmul %arg1, %[[W_KN]] {candidate = "wmma_64_aligned"}
	// CHECK: kw.matmul %arg2, %[[W_NK]] {candidate = "tiled", transpose_b = true}
	kw.weight @ws : tensor<256x128xf16>

	func.func @shared_weight_partial_prepack(
		%x1: tensor<128x128xf16>,
		%x2: tensor<128x128xf16>,
		%x_small: tensor<16x128xf16>)
		-> (tensor<128x256xf32>, tensor<128x256xf32>, tensor<16x256xf32>) {
		%w = kw.get_weight @ws : tensor<256x128xf16>
		%a = kw.matmul %x1, %w {transpose_b = true} : (tensor<128x128xf16>, tensor<256x128xf16>) -> tensor<128x256xf32>
		%b = kw.matmul %x2, %w {transpose_b = true} : (tensor<128x128xf16>, tensor<256x128xf16>) -> tensor<128x256xf32>
		%c = kw.matmul %x_small, %w {transpose_b = true} : (tensor<16x128xf16>, tensor<256x128xf16>) -> tensor<16x256xf32>
		return %a, %b, %c : tensor<128x256xf32>, tensor<128x256xf32>, tensor<16x256xf32>
	}
}

// -----

// 场景 3：用户显式指定 candidate = "tiled" 时，跳过自动预打包
module {
	// CHECK-LABEL: module {
	// CHECK: kw.weight @w_pin : tensor<256x128xf16>
	// CHECK-NOT: @w_pin_kn
	// CHECK-LABEL: func.func @pinned_tiled_skip
	// CHECK: kw.matmul {{.*}} {candidate = "tiled", transpose_b = true}
	kw.weight @w_pin : tensor<256x128xf16> {layout = "NK", source = "w_pin", transform = "none"}

	func.func @pinned_tiled_skip(%x: tensor<128x128xf16>) -> tensor<128x256xf32> {
		%w = kw.get_weight @w_pin : tensor<256x128xf16>
		%y = kw.matmul %x, %w {candidate = "tiled", transpose_b = true} : (tensor<128x128xf16>, tensor<256x128xf16>) -> tensor<128x256xf32>
		return %y : tensor<128x256xf32>
	}
}

// -----

// 场景 4：FP32 权重跳过预打包
module {
	// CHECK-LABEL: module {
	// CHECK: kw.weight @w_f32 : tensor<256x128xf32>
	// CHECK-NOT: @w_f32_kn
	// CHECK-LABEL: func.func @fp32_skip
	// CHECK: kw.matmul {{.*}} {candidate = "tiled", transpose_b = true}
	kw.weight @w_f32 : tensor<256x128xf32> {layout = "NK", source = "w_f32", transform = "none"}

	func.func @fp32_skip(%x: tensor<128x128xf32>) -> tensor<128x256xf32> {
		%w = kw.get_weight @w_f32 : tensor<256x128xf32>
		%y = kw.matmul %x, %w {transpose_b = true} : (tensor<128x128xf32>, tensor<256x128xf32>) -> tensor<128x256xf32>
		return %y : tensor<128x256xf32>
	}
}
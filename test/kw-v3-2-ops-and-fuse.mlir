// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-prepack-weights --kw-fuse-silu-mul --kw-dispatch-gemm | %filecheck %s

// 场景 1：5 个新增算子基础校验通过（silu/mul/add 为 f32，softmax 支持 f32/f16）
module {
	// CHECK-LABEL: func.func @elemwise_and_softmax_valid
	// CHECK: kw.silu
	// CHECK: kw.mul
	// CHECK: kw.add
	// CHECK: kw.softmax
	// CHECK: kw.softmax
	func.func @elemwise_and_softmax_valid(%x: tensor<32x64xf32>, %y: tensor<32x64xf32>, %h: tensor<32x64xf16>) -> (tensor<32x64xf32>, tensor<32x64xf32>, tensor<32x64xf16>) {
		%s = kw.silu %x : tensor<32x64xf32> -> tensor<32x64xf32>
		%m = kw.mul %s, %y : (tensor<32x64xf32>, tensor<32x64xf32>) -> tensor<32x64xf32>
		%a = kw.add %m, %x : (tensor<32x64xf32>, tensor<32x64xf32>) -> tensor<32x64xf32>
		%sm32 = kw.softmax %a : tensor<32x64xf32> -> tensor<32x64xf32>
		%sm16 = kw.softmax %h : tensor<32x64xf16> -> tensor<32x64xf16>
		return %s, %sm32, %sm16 : tensor<32x64xf32>, tensor<32x64xf32>, tensor<32x64xf16>
	}
}

// -----

// 场景 2：正序 mul(silu(gate), up) -> silu_mul(gate, up)
module {
	// CHECK-LABEL: func.func @fuse_silu_mul_lhs(
	// CHECK-SAME: %[[G:[a-zA-Z0-9_]+]]: tensor<16x64xf32>,
	// CHECK-SAME: %[[U:[a-zA-Z0-9_]+]]: tensor<16x64xf32>)
	// CHECK-NOT: kw.silu %
	// CHECK-NOT: kw.mul
	// CHECK: %[[OUT:[a-zA-Z0-9_]+]] = kw.silu_mul %[[G]], %[[U]] : (tensor<16x64xf32>, tensor<16x64xf32>) -> tensor<16x64xf32>
	// CHECK: return %[[OUT]]
	func.func @fuse_silu_mul_lhs(%gate: tensor<16x64xf32>, %up: tensor<16x64xf32>) -> tensor<16x64xf32> {
		%s = kw.silu %gate : tensor<16x64xf32> -> tensor<16x64xf32>
		%y = kw.mul %s, %up : (tensor<16x64xf32>, tensor<16x64xf32>) -> tensor<16x64xf32>
		return %y : tensor<16x64xf32>
	}
}

// -----

// 场景 3：反序 mul(up, silu(gate)) -> silu_mul(gate, up)（参数顺序必须正确归位）
module {
	// CHECK-LABEL: func.func @fuse_silu_mul_rhs(
	// CHECK-SAME: %[[G:[a-zA-Z0-9_]+]]: tensor<16x64xf32>,
	// CHECK-SAME: %[[U:[a-zA-Z0-9_]+]]: tensor<16x64xf32>)
	// CHECK-NOT: kw.silu %
	// CHECK-NOT: kw.mul
	// CHECK: %[[OUT:[a-zA-Z0-9_]+]] = kw.silu_mul %[[G]], %[[U]] : (tensor<16x64xf32>, tensor<16x64xf32>) -> tensor<16x64xf32>
	// CHECK: return %[[OUT]]
	func.func @fuse_silu_mul_rhs(%gate: tensor<16x64xf32>, %up: tensor<16x64xf32>) -> tensor<16x64xf32> {
		%s = kw.silu %gate : tensor<16x64xf32> -> tensor<16x64xf32>
		%y = kw.mul %up, %s : (tensor<16x64xf32>, tensor<16x64xf32>) -> tensor<16x64xf32>
		return %y : tensor<16x64xf32>
	}
}

// -----

// 场景 4：多消费者保护 —— %s 同时被 mul 和 return 消费，绝不融合
module {
	// CHECK-LABEL: func.func @multi_use_no_fuse
	// CHECK: kw.silu
	// CHECK: kw.mul
	// CHECK-NOT: kw.silu_mul
	func.func @multi_use_no_fuse(%gate: tensor<16x64xf32>, %up: tensor<16x64xf32>) -> (tensor<16x64xf32>, tensor<16x64xf32>) {
		%s = kw.silu %gate : tensor<16x64xf32> -> tensor<16x64xf32>
		%y = kw.mul %s, %up : (tensor<16x64xf32>, tensor<16x64xf32>) -> tensor<16x64xf32>
		return %s, %y : tensor<16x64xf32>, tensor<16x64xf32>
	}
}

// -----

// 场景 5：完整 FP16 SwiGLU FFN + Residual（验证与 PrepackWeightsPass / DispatchGemmPass 无缝组合）
module {
	// CHECK-DAG: kw.weight @wg_kn : tensor<128x512xf16> {layout = "KN", source = "wg", transform = "transpose_2d"}
	// CHECK-DAG: kw.weight @wu_kn : tensor<128x512xf16> {layout = "KN", source = "wu", transform = "transpose_2d"}
	// CHECK-DAG: kw.weight @wd_kn : tensor<512x128xf16> {layout = "KN", source = "wd", transform = "transpose_2d"}
	// CHECK-LABEL: func.func @swiglu_ffn_residual(
	// CHECK: kw.matmul {{.*}} {candidate = "wmma_64_aligned"}
	// CHECK: kw.matmul {{.*}} {candidate = "wmma_64_aligned"}
	// CHECK-NOT: kw.silu
	// CHECK-NOT: kw.mul
	// CHECK: kw.silu_mul
	// CHECK: kw.cast {{.*}} : tensor<128x512xf32> -> tensor<128x512xf16>
	// CHECK: kw.matmul {{.*}} {candidate = "wmma_64_aligned"}
	// CHECK: kw.cast {{.*}} : tensor<128x128xf16> -> tensor<128x128xf32>
	// CHECK: kw.add
	kw.weight @wg : tensor<512x128xf16> {layout = "NK", source = "wg", transform = "none"}
	kw.weight @wu : tensor<512x128xf16> {layout = "NK", source = "wu", transform = "none"}
	kw.weight @wd : tensor<128x512xf16> {layout = "NK", source = "wd", transform = "none"}

	func.func @swiglu_ffn_residual(%x: tensor<128x128xf16>) -> tensor<128x128xf32> {
		%wg = kw.get_weight @wg : tensor<512x128xf16>
		%wu = kw.get_weight @wu : tensor<512x128xf16>
		%wd = kw.get_weight @wd : tensor<128x512xf16>
		%gate = kw.matmul %x, %wg {transpose_b = true} : (tensor<128x128xf16>, tensor<512x128xf16>) -> tensor<128x512xf32>
		%up = kw.matmul %x, %wu {transpose_b = true} : (tensor<128x128xf16>, tensor<512x128xf16>) -> tensor<128x512xf32>
		%s = kw.silu %gate : tensor<128x512xf32> -> tensor<128x512xf32>
		%h = kw.mul %s, %up : (tensor<128x512xf32>, tensor<128x512xf32>) -> tensor<128x512xf32>
		%h_f16 = kw.cast %h : tensor<128x512xf32> -> tensor<128x512xf16>
		%down = kw.matmul %h_f16, %wd {transpose_b = true} : (tensor<128x512xf16>, tensor<128x512xf16>) -> tensor<128x128xf32>
		%x_f32 = kw.cast %x : tensor<128x128xf16> -> tensor<128x128xf32>
		%y = kw.add %x_f32, %down : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
		return %y : tensor<128x128xf32>
	}
}
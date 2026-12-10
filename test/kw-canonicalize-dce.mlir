// RUN: %kw_opt %s --canonicalize --symbol-dce | %filecheck %s

// @unused 无任何引用，应被 --symbol-dce 清理；@used 仍被引用，必须保留。
// CHECK-NOT: kw.weight @unused
// CHECK: kw.weight @used : tensor<8x4xf32>
module {
	kw.weight @unused : tensor<4x4xf32>
	kw.weight @used : tensor<8x4xf32>

	// 1. 连续两次转置抵消 + 死 relu 自动 DCE
	// CHECK-LABEL: func.func @double_transpose_and_dce
	// CHECK-NOT: kw.transpose
	// CHECK-NOT: kw.relu
	// CHECK: return %arg0 : tensor<4x8xf32>
	func.func @double_transpose_and_dce(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
		%dead = kw.relu %x : tensor<4x8xf32> -> tensor<4x8xf32>
		%t1 = kw.transpose %x : tensor<4x8xf32> -> tensor<8x4xf32>
		%t2 = kw.transpose %t1 : tensor<8x4xf32> -> tensor<4x8xf32>
		return %t2 : tensor<4x8xf32>
	}

	// 2. 内层转置存在共享使用者：外层消除，内层必须安全保留
	// CHECK-LABEL: func.func @shared_inner_transpose
	// CHECK: %[[T1:.*]] = kw.transpose %arg0 : tensor<4x8xf32> -> tensor<8x4xf32>
	// CHECK-NOT: kw.transpose
	// CHECK: return %[[T1]], %arg0 : tensor<8x4xf32>, tensor<4x8xf32>
	func.func @shared_inner_transpose(%x: tensor<4x8xf32>) -> (tensor<8x4xf32>, tensor<4x8xf32>) {
		%t1 = kw.transpose %x : tensor<4x8xf32> -> tensor<8x4xf32>
		%t2 = kw.transpose %t1 : tensor<8x4xf32> -> tensor<4x8xf32>
		return %t1, %t2 : tensor<8x4xf32>, tensor<4x8xf32>
	}

	func.func @keep_used() -> tensor<8x4xf32> {
		%w = kw.get_weight @used : tensor<8x4xf32>
		return %w : tensor<8x4xf32>
	}
}
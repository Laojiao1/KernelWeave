// RUN: %kw_opt %s --kw-verify-graph --canonicalize | %filecheck %s

module {
	// 1. 2D 省略默认 perm=[1,0] 与 4D 显式 perm=[0,2,1,3]
	// CHECK-LABEL: func.func @single_2d_and_4d
	// CHECK: %[[T2:.*]] = kw.transpose %arg0 : tensor<4x8xf32> -> tensor<8x4xf32>
	// CHECK: %[[T4:.*]] = kw.transpose %arg1 {perm = array<i64: 0, 2, 1, 3>} : tensor<2x17x8x64xf16> -> tensor<2x8x17x64xf16>
	// CHECK: return %[[T2]], %[[T4]]
	func.func @single_2d_and_4d(%x: tensor<4x8xf32>, %q: tensor<2x17x8x64xf16>)
		-> (tensor<8x4xf32>, tensor<2x8x17x64xf16>) {
		%t2 = kw.transpose %x : tensor<4x8xf32> -> tensor<8x4xf32>
		%t4 = kw.transpose %q {perm = array<i64: 0, 2, 1, 3>}
			: tensor<2x17x8x64xf16> -> tensor<2x8x17x64xf16>
		return %t2, %t4 : tensor<8x4xf32>, tensor<2x8x17x64xf16>
	}

	// 2. 恒等置换直接消除
	// CHECK-LABEL: func.func @fold_identity
	// CHECK-NOT: kw.transpose
	// CHECK: return %arg0 : tensor<2x8x17x64xf16>
	func.func @fold_identity(%q: tensor<2x8x17x64xf16>) -> tensor<2x8x17x64xf16> {
		%t = kw.transpose %q {perm = array<i64: 0, 1, 2, 3>}
			: tensor<2x8x17x64xf16> -> tensor<2x8x17x64xf16>
		return %t : tensor<2x8x17x64xf16>
	}

	// 3. [2,2,2] 反例（单消费者）：[1,0,2] 接 [0,2,1] 不得消除，应折叠为组合置换 [1,2,0]
	// CHECK-LABEL: func.func @counterexample_single_use_fold
	// CHECK: %[[C:.*]] = kw.transpose %arg0 {perm = array<i64: 1, 2, 0>} : tensor<2x2x2xf32> -> tensor<2x2x2xf32>
	// CHECK-NOT: kw.transpose
	// CHECK: return %[[C]] : tensor<2x2x2xf32>
	func.func @counterexample_single_use_fold(%x: tensor<2x2x2xf32>) -> tensor<2x2x2xf32> {
		%t1 = kw.transpose %x {perm = array<i64: 1, 0, 2>} : tensor<2x2x2xf32> -> tensor<2x2x2xf32>
		%t2 = kw.transpose %t1 {perm = array<i64: 0, 2, 1>} : tensor<2x2x2xf32> -> tensor<2x2x2xf32>
		return %t2 : tensor<2x2x2xf32>
	}

	// 4. [2,2,2] 反例（多消费者）：内层有外部使用且非恒等，必须保留两条原转置
	// CHECK-LABEL: func.func @counterexample_multi_use_keep
	// CHECK: %[[T1:.*]] = kw.transpose %arg0 {perm = array<i64: 1, 0, 2>} : tensor<2x2x2xf32> -> tensor<2x2x2xf32>
	// CHECK: %[[T2:.*]] = kw.transpose %[[T1]] {perm = array<i64: 0, 2, 1>} : tensor<2x2x2xf32> -> tensor<2x2x2xf32>
	// CHECK: return %[[T1]], %[[T2]]
	func.func @counterexample_multi_use_keep(%x: tensor<2x2x2xf32>)
		-> (tensor<2x2x2xf32>, tensor<2x2x2xf32>) {
		%t1 = kw.transpose %x {perm = array<i64: 1, 0, 2>} : tensor<2x2x2xf32> -> tensor<2x2x2xf32>
		%t2 = kw.transpose %t1 {perm = array<i64: 0, 2, 1>} : tensor<2x2x2xf32> -> tensor<2x2x2xf32>
		return %t1, %t2 : tensor<2x2x2xf32>, tensor<2x2x2xf32>
	}

	// 5. 三阶逆置换 [1,2,0] 接 [2,0,1] -> 恒等消除
	// CHECK-LABEL: func.func @cancel_3cycle_inverse
	// CHECK-NOT: kw.transpose
	// CHECK: return %arg0 : tensor<2x3x4xf32>
	func.func @cancel_3cycle_inverse(%x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
		%t1 = kw.transpose %x {perm = array<i64: 1, 2, 0>} : tensor<2x3x4xf32> -> tensor<3x4x2xf32>
		%t2 = kw.transpose %t1 {perm = array<i64: 2, 0, 1>} : tensor<3x4x2xf32> -> tensor<2x3x4xf32>
		return %t2 : tensor<2x3x4xf32>
	}

	// 6. 4D MHA 互逆置换 [0,2,1,3] 接 [0,2,1,3] -> 恒等消除
	// CHECK-LABEL: func.func @cancel_4d_mha
	// CHECK-NOT: kw.transpose
	// CHECK: return %arg0 : tensor<2x17x8x64xf16>
	func.func @cancel_4d_mha(%q: tensor<2x17x8x64xf16>) -> tensor<2x17x8x64xf16> {
		%t1 = kw.transpose %q {perm = array<i64: 0, 2, 1, 3>}
			: tensor<2x17x8x64xf16> -> tensor<2x8x17x64xf16>
		%t2 = kw.transpose %t1 {perm = array<i64: 0, 2, 1, 3>}
			: tensor<2x8x17x64xf16> -> tensor<2x17x8x64xf16>
		return %t2 : tensor<2x17x8x64xf16>
	}

	// 7. 4D 单消费者组合置换：[0,2,1,3] 接 [0,1,3,2] -> [0,2,3,1]
	// CHECK-LABEL: func.func @compose_4d_single_use
	// CHECK: %[[C:.*]] = kw.transpose %arg0 {perm = array<i64: 0, 2, 3, 1>} : tensor<2x3x4x5xf32> -> tensor<2x4x5x3xf32>
	// CHECK-NOT: kw.transpose
	// CHECK: return %[[C]] : tensor<2x4x5x3xf32>
	func.func @compose_4d_single_use(%x: tensor<2x3x4x5xf32>) -> tensor<2x4x5x3xf32> {
		%t1 = kw.transpose %x {perm = array<i64: 0, 2, 1, 3>}
			: tensor<2x3x4x5xf32> -> tensor<2x4x3x5xf32>
		%t2 = kw.transpose %t1 {perm = array<i64: 0, 1, 3, 2>}
			: tensor<2x4x3x5xf32> -> tensor<2x4x5x3xf32>
		return %t2 : tensor<2x4x5x3xf32>
	}
}
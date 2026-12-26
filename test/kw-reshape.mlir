// RUN: %kw_opt %s --split-input-file --canonicalize | %filecheck %s

// 用例 1：1D->2D->3D->4D 合法解析与打印，中间有计算阻断折叠
// CHECK-LABEL: func.func @reshape_rank_roundtrip(
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<128xf32>) -> tensor<2x4x4x4xf32>
// CHECK: %[[R1:.*]] = kw.reshape %[[X]] : tensor<128xf32> -> tensor<8x16xf32>
// CHECK: %[[A1:.*]] = kw.relu %[[R1]] : tensor<8x16xf32> -> tensor<8x16xf32>
// CHECK: %[[R2:.*]] = kw.reshape %[[A1]] : tensor<8x16xf32> -> tensor<2x4x16xf32>
// CHECK: %[[A2:.*]] = kw.relu %[[R2]] : tensor<2x4x16xf32> -> tensor<2x4x16xf32>
// CHECK: %[[R3:.*]] = kw.reshape %[[A2]] : tensor<2x4x16xf32> -> tensor<2x4x4x4xf32>
// CHECK: return %[[R3]] : tensor<2x4x4x4xf32>
module {
	func.func @reshape_rank_roundtrip(%x: tensor<128xf32>) -> tensor<2x4x4x4xf32> {
		%r1 = kw.reshape %x : tensor<128xf32> -> tensor<8x16xf32>
		%a1 = kw.relu %r1 : tensor<8x16xf32> -> tensor<8x16xf32>
		%r2 = kw.reshape %a1 : tensor<8x16xf32> -> tensor<2x4x16xf32>
		%a2 = kw.relu %r2 : tensor<2x4x16xf32> -> tensor<2x4x16xf32>
		%r3 = kw.reshape %a2 : tensor<2x4x16xf32> -> tensor<2x4x4x4xf32>
		return %r3 : tensor<2x4x4x4xf32>
	}
}

// -----

// 用例 2：恒等 reshape 消除，以及 3D->4D->3D 往返折叠回原值
// CHECK-LABEL: func.func @reshape_identity_and_roundtrip_fold(
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<2x17x64xf16>) -> tensor<2x17x64xf16>
// CHECK-NOT: kw.reshape
// CHECK: return %[[X]] : tensor<2x17x64xf16>
module {
	func.func @reshape_identity_and_roundtrip_fold(%x: tensor<2x17x64xf16>) -> tensor<2x17x64xf16> {
		%id = kw.reshape %x : tensor<2x17x64xf16> -> tensor<2x17x64xf16>
		%r4d = kw.reshape %id : tensor<2x17x64xf16> -> tensor<2x17x2x32xf16>
		%back = kw.reshape %r4d : tensor<2x17x2x32xf16> -> tensor<2x17x64xf16>
		return %back : tensor<2x17x64xf16>
	}
}

// -----

// 用例 3：链式 reshape 折叠为单跳，且内层仍被其他算子使用时必须安全保留
// CHECK-LABEL: func.func @reshape_chain_and_multi_use(
// CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<2x17x64xf32>) -> (tensor<2x17x2x32xf32>, tensor<34x64xf32>)
// CHECK: %[[INNER:.*]] = kw.reshape %[[X]] : tensor<2x17x64xf32> -> tensor<2x17x2x32xf32>
// CHECK: %[[OUTER:.*]] = kw.reshape %[[X]] : tensor<2x17x64xf32> -> tensor<34x64xf32>
// CHECK: return %[[INNER]], %[[OUTER]] : tensor<2x17x2x32xf32>, tensor<34x64xf32>
module {
	func.func @reshape_chain_and_multi_use(%x: tensor<2x17x64xf32>) -> (tensor<2x17x2x32xf32>, tensor<34x64xf32>) {
		%inner = kw.reshape %x : tensor<2x17x64xf32> -> tensor<2x17x2x32xf32>
		%outer = kw.reshape %inner : tensor<2x17x2x32xf32> -> tensor<34x64xf32>
		return %inner, %outer : tensor<2x17x2x32xf32>, tensor<34x64xf32>
	}
}
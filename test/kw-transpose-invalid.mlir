// RUN: %kw_opt %s --split-input-file --verify-diagnostics

// 负例 1：拒绝 1D 转置
module {
	func.func @rank_1d(%x: tensor<8xf32>) -> tensor<8xf32> {
		// expected-error @+1 {{transpose requires matching 2D-4D input and result tensors}}
		%y = kw.transpose %x {perm = array<i64: 0>} : tensor<8xf32> -> tensor<8xf32>
		return %y : tensor<8xf32>
	}
}

// -----

// 负例 2：3D 省略 perm（默认 [1, 0] 长度不匹配）
module {
	func.func @omitted_perm_3d(%x: tensor<2x3x4xf32>) -> tensor<3x2x4xf32> {
		// expected-error @+1 {{perm must be a valid permutation of [0, 3)}}
		%y = kw.transpose %x : tensor<2x3x4xf32> -> tensor<3x2x4xf32>
		return %y : tensor<3x2x4xf32>
	}
}

// -----

// 负例 3：perm 轴越界
module {
	func.func @axis_oob(%x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
		// expected-error @+1 {{perm must be a valid permutation of [0, 3)}}
		%y = kw.transpose %x {perm = array<i64: 0, 1, 3>} : tensor<2x3x4xf32> -> tensor<2x3x4xf32>
		return %y : tensor<2x3x4xf32>
	}
}

// -----

// 负例 4：perm 存在重复轴
module {
	func.func @axis_dup(%x: tensor<2x3x4xf32>) -> tensor<2x4x4xf32> {
		// expected-error @+1 {{perm must be a valid permutation of [0, 3)}}
		%y = kw.transpose %x {perm = array<i64: 0, 2, 2>} : tensor<2x3x4xf32> -> tensor<2x4x4xf32>
		return %y : tensor<2x4x4xf32>
	}
}

// -----

// 负例 5：输出形状与 perm 不匹配
module {
	func.func @shape_mismatch(%x: tensor<2x17x8x64xf16>) -> tensor<2x17x8x64xf16> {
		// expected-error @+1 {{result shape must be transposed input shape}}
		%y = kw.transpose %x {perm = array<i64: 0, 2, 1, 3>}
			: tensor<2x17x8x64xf16> -> tensor<2x17x8x64xf16>
		return %y : tensor<2x17x8x64xf16>
	}
}

// -----

// 负例 6：输入输出元素类型不一致
module {
	func.func @dtype_mismatch(%x: tensor<2x17x8x64xf16>) -> tensor<2x8x17x64xf32> {
		// expected-error @+1 {{input and result element types must match}}
		%y = kw.transpose %x {perm = array<i64: 0, 2, 1, 3>}
			: tensor<2x17x8x64xf16> -> tensor<2x8x17x64xf32>
		return %y : tensor<2x8x17x64xf32>
	}
}

// -----

// 负例 7：kw_rt.transpose 非法重复轴
module {
	func.func @rt_axis_dup(%in: !kw_rt.buffer<tensor<2x3x4xf32>>, %out: !kw_rt.buffer<tensor<2x4x4xf32>>, %st: !kw_rt.stream) -> i32 {
		// expected-error @+1 {{perm must be a valid permutation of [0, 3)}}
		kw_rt.transpose %in, %out, %st {perm = array<i64: 0, 2, 2>}
			: (<tensor<2x3x4xf32>>, <tensor<2x4x4xf32>>, !kw_rt.stream)
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}
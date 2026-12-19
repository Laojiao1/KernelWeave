// RUN: %kw_opt %s --split-input-file --verify-diagnostics

// 负例 1：引用未定义的权重符号
module {
	func.func @missing_weight() -> tensor<4x4xf32> {
		// expected-error @+1 {{references undefined weight symbol @nope}}
		%w = kw.get_weight @nope : tensor<4x4xf32>
		return %w : tensor<4x4xf32>
	}
}

// -----

// 负例 2：get_weight 类型与顶层 weight 声明不匹配
module {
	kw.weight @w1 : tensor<4x8xf32>
	func.func @weight_type_mismatch() -> tensor<8x4xf32> {
		// expected-error @+1 {{does not match declared weight type}}
		%w = kw.get_weight @w1 : tensor<8x4xf32>
		return %w : tensor<8x4xf32>
	}
}

// -----

// 负例 3：matmul 收缩维 K 不匹配
module {
	func.func @matmul_k_mismatch(%a: tensor<4x8xf32>, %b: tensor<6x4xf32>) -> tensor<4x4xf32> {
		// expected-error @+1 {{contraction dimension mismatch}}
		%c = kw.matmul %a, %b : (tensor<4x8xf32>, tensor<6x4xf32>) -> tensor<4x4xf32>
		return %c : tensor<4x4xf32>
	}
}

// -----

// 负例 4：matmul 包含动态维度 '?'
module {
	func.func @matmul_dynamic(%a: tensor<?x8xf32>, %b: tensor<8x4xf32>) -> tensor<?x4xf32> {
		// expected-error @+1 {{must have static positive dimensions}}
		%c = kw.matmul %a, %b : (tensor<?x8xf32>, tensor<8x4xf32>) -> tensor<?x4xf32>
		return %c : tensor<?x4xf32>
	}
}

// -----

// 负例 5：bias_add 长度与输入列数不匹配
module {
	func.func @bias_len_mismatch(%x: tensor<4x8xf32>, %b: tensor<6xf32>) -> tensor<4x8xf32> {
		// expected-error @+1 {{bias length 6 does not match input columns 8}}
		%y = kw.bias_add %x, %b : (tensor<4x8xf32>, tensor<6xf32>) -> tensor<4x8xf32>
		return %y : tensor<4x8xf32>
	}
}

// -----

// 负例 6：transpose 输出形状不是输入转置
module {
	func.func @transpose_bad_shape(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
		// expected-error @+1 {{result shape must be transposed input shape}}
		%y = kw.transpose %x : tensor<4x8xf32> -> tensor<4x8xf32>
		return %y : tensor<4x8xf32>
	}
}

// -----

// 负例 7：bias_relu 偏置长度与输入列数不匹配
module {
	func.func @bias_relu_len_mismatch(%x: tensor<4x8xf32>, %b: tensor<6xf32>) -> tensor<4x8xf32> {
		// expected-error @+1 {{bias length 6 does not match input columns 8}}
		%y = kw.bias_relu %x, %b : (tensor<4x8xf32>, tensor<6xf32>) -> tensor<4x8xf32>
		return %y : tensor<4x8xf32>
	}
}

// -----

// 负例 8：bias_relu 当前仅支持 f32，f16 应在图层 Verifier 阶段直接拦截
module {
	func.func @bias_relu_f16_unsupported(%x: tensor<4x8xf16>, %b: tensor<8xf16>) -> tensor<4x8xf16> {
		// expected-error @+1 {{currently only supports f32 tensors}}
		%y = kw.bias_relu %x, %b : (tensor<4x8xf16>, tensor<8xf16>) -> tensor<4x8xf16>
		return %y : tensor<4x8xf16>
	}
}
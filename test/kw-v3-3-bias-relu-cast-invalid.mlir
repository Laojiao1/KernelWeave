// RUN: %kw_opt %s --split-input-file --verify-diagnostics

// 负例 1：输出必须为 f16
module {
	func.func @bad_res_f32(%x: tensor<16x64xf32>, %b: tensor<64xf32>) -> tensor<16x64xf32> {
		// expected-error @+1 {{requires f32 input/bias and f16 result}}
		%y = kw.bias_relu_cast %x, %b : (tensor<16x64xf32>, tensor<64xf32>) -> tensor<16x64xf32>
		return %y : tensor<16x64xf32>
	}
}

// -----

// 负例 2：输入必须为 f32
module {
	func.func @bad_in_f16(%x: tensor<16x64xf16>, %b: tensor<64xf32>) -> tensor<16x64xf16> {
		// expected-error @+1 {{requires f32 input/bias and f16 result}}
		%y = kw.bias_relu_cast %x, %b : (tensor<16x64xf16>, tensor<64xf32>) -> tensor<16x64xf16>
		return %y : tensor<16x64xf16>
	}
}

// -----

// 负例 3：bias 长度必须与输入列数一致
module {
	func.func @bad_bias_len(%x: tensor<16x64xf32>, %b: tensor<32xf32>) -> tensor<16x64xf16> {
		// expected-error @+1 {{bias length 32 does not match input columns 64}}
		%y = kw.bias_relu_cast %x, %b : (tensor<16x64xf32>, tensor<32xf32>) -> tensor<16x64xf16>
		return %y : tensor<16x64xf16>
	}
}

// -----

// 负例 4：输入与输出必须为 2D，bias 必须为 1D
module {
	func.func @bad_rank_3d(%x: tensor<2x16x64xf32>, %b: tensor<64xf32>) -> tensor<2x16x64xf16> {
		// expected-error @+1 {{expected 2D input, 1D bias, and 2D result}}
		%y = kw.bias_relu_cast %x, %b : (tensor<2x16x64xf32>, tensor<64xf32>) -> tensor<2x16x64xf16>
		return %y : tensor<2x16x64xf16>
	}
}
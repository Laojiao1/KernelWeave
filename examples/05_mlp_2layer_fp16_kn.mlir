module {
	kw.weight @w1_kn : tensor<128x256xf16> {layout = "KN", source = "w1", transform = "transpose_2d"}
	kw.weight @b1 : tensor<256xf32> {layout = "1D", source = "b1", transform = "none"}
	kw.weight @w2_kn : tensor<256x64xf16> {layout = "KN", source = "w2", transform = "transpose_2d"}
	kw.weight @b2 : tensor<64xf32> {layout = "1D", source = "b2", transform = "none"}

	func.func @forward(%x: tensor<128x128xf16>) -> tensor<128x64xf32> {
		%w1 = kw.get_weight @w1_kn : tensor<128x256xf16>
		%b1 = kw.get_weight @b1 : tensor<256xf32>
		%h1 = kw.matmul %x, %w1 {transpose_b = false} : (tensor<128x128xf16>, tensor<128x256xf16>) -> tensor<128x256xf32>
		%h2 = kw.bias_add %h1, %b1 : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
		%h3 = kw.relu %h2 : tensor<128x256xf32> -> tensor<128x256xf32>
		%h3_f16 = kw.cast %h3 : tensor<128x256xf32> -> tensor<128x256xf16>

		%w2 = kw.get_weight @w2_kn : tensor<256x64xf16>
		%b2 = kw.get_weight @b2 : tensor<64xf32>
		%y1 = kw.matmul %h3_f16, %w2 {transpose_b = false} : (tensor<128x256xf16>, tensor<256x64xf16>) -> tensor<128x64xf32>
		%y2 = kw.bias_add %y1, %b2 : (tensor<128x64xf32>, tensor<64xf32>) -> tensor<128x64xf32>
		return %y2 : tensor<128x64xf32>
	}
}
module {
	kw.weight @w1 : tensor<256x128xf32> {layout = "NK", source = "w1", transform = "none"}
	kw.weight @b1 : tensor<256xf32> {layout = "1D", source = "b1", transform = "none"}

	func.func @forward(%x: tensor<128x128xf32>) -> tensor<128x256xf32> {
		%w1 = kw.get_weight @w1 : tensor<256x128xf32>
		%b1 = kw.get_weight @b1 : tensor<256xf32>
		%h1 = kw.matmul %x, %w1 {transpose_b = true} : (tensor<128x128xf32>, tensor<256x128xf32>) -> tensor<128x256xf32>
		%h2 = kw.bias_add %h1, %b1 : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
		return %h2 : tensor<128x256xf32>
	}
}
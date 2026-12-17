module {
	// 第 1 层：37 * 259 * 131 = 1,255,373 >= 1,048,576 -> 开启预打包后自动转 KN 并命中 wmma_64_general
	// 第 2 层：37 * 67 * 259  = 642,061   <  1,048,576 -> 开启预打包后仍自动跳过，保留 NK 走 tiled
	kw.weight @w1 : tensor<259x131xf16> {layout = "NK", source = "w1", transform = "none"}
	kw.weight @b1 : tensor<259xf32> {layout = "1D", source = "b1", transform = "none"}
	kw.weight @w2 : tensor<67x259xf16> {layout = "NK", source = "w2", transform = "none"}
	kw.weight @b2 : tensor<67xf32> {layout = "1D", source = "b2", transform = "none"}

	func.func @forward(%x: tensor<37x131xf16>) -> tensor<37x67xf32> {
		%w1 = kw.get_weight @w1 : tensor<259x131xf16>
		%b1 = kw.get_weight @b1 : tensor<259xf32>
		%h1 = kw.matmul %x, %w1 {transpose_b = true} : (tensor<37x131xf16>, tensor<259x131xf16>) -> tensor<37x259xf32>
		%h2 = kw.bias_add %h1, %b1 : (tensor<37x259xf32>, tensor<259xf32>) -> tensor<37x259xf32>
		%h3 = kw.relu %h2 : tensor<37x259xf32> -> tensor<37x259xf32>
		%h3_f16 = kw.cast %h3 : tensor<37x259xf32> -> tensor<37x259xf16>

		%w2 = kw.get_weight @w2 : tensor<67x259xf16>
		%b2 = kw.get_weight @b2 : tensor<67xf32>
		%y1 = kw.matmul %h3_f16, %w2 {transpose_b = true} : (tensor<37x259xf16>, tensor<67x259xf16>) -> tensor<37x67xf32>
		%y2 = kw.bias_add %y1, %b2 : (tensor<37x67xf32>, tensor<67xf32>) -> tensor<37x67xf32>
		return %y2 : tensor<37x67xf32>
	}
}
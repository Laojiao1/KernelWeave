// RUN: %kw_opt %s --kw-verify-graph | %filecheck %s

// CHECK: kw.weight @w1 : tensor<256x128xf32> {source = "w1"}
// CHECK: kw.weight @b1 : tensor<256xf32> {layout = "1D", source = "b1"}
// CHECK-LABEL: func.func @linear_relu
// CHECK: %[[W:.*]] = kw.get_weight @w1 : tensor<256x128xf32>
// CHECK: %[[B:.*]] = kw.get_weight @b1 : tensor<256xf32>
// CHECK: %[[MM:.*]] = kw.matmul %arg0, %[[W]] {transpose_b = true} : (tensor<128x128xf32>, tensor<256x128xf32>) -> tensor<128x256xf32>
// CHECK: %[[ADD:.*]] = kw.bias_add %[[MM]], %[[B]] : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
// CHECK: %[[RELU:.*]] = kw.relu %[[ADD]] : tensor<128x256xf32> -> tensor<128x256xf32>
// CHECK: return %[[RELU]] : tensor<128x256xf32>

module {
	kw.weight @w1 : tensor<256x128xf32> {layout = "NK", source = "w1", transform = "none"}
	kw.weight @b1 : tensor<256xf32> {layout = "1D", source = "b1", transform = "none"}

	func.func @linear_relu(%x: tensor<128x128xf32>) -> tensor<128x256xf32> {
		%w = kw.get_weight @w1 : tensor<256x128xf32>
		%b = kw.get_weight @b1 : tensor<256xf32>
		%mm = kw.matmul %x, %w {transpose_b = true} : (tensor<128x128xf32>, tensor<256x128xf32>) -> tensor<128x256xf32>
		%add = kw.bias_add %mm, %b : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
		%relu = kw.relu %add : tensor<128x256xf32> -> tensor<128x256xf32>
		return %relu : tensor<128x256xf32>
	}
}
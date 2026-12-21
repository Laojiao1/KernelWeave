// RUN: %kw_opt %s --kw-verify-graph --kw-dispatch-gemm --kw-lower-to-rt | %filecheck %s

// CHECK-NOT: kw.weight
// CHECK-NOT: kw.matmul
// CHECK-LABEL: func.func @forward(
// CHECK-SAME: %[[X:.*]]: !kw_rt.buffer<tensor<128x128xf32>>,
// CHECK-SAME: %[[OUT:.*]]: !kw_rt.buffer<tensor<128x64xf32>>,
// CHECK-SAME: %[[WT:.*]]: !kw_rt.weight_table,
// CHECK-SAME: %[[WS:.*]]: !kw_rt.workspace,
// CHECK-SAME: %[[ST:.*]]: !kw_rt.stream) -> i32
// CHECK-SAME: kw.num_inputs = 1 : i32
// CHECK-SAME: kw.num_outputs = 1 : i32
// CHECK-SAME: kw.workspace_bytes = 0 : i64
// CHECK: %[[W1:.*]] = kw_rt.get_weight %[[WT]] {name = "w1"}
// CHECK: %[[B1:.*]] = kw_rt.get_weight %[[WT]] {name = "b1"}
// CHECK: %[[H1:.*]] = kw_rt.alloc %[[ST]] : (!kw_rt.stream) -> <tensor<128x256xf32>>
// CHECK: kw_rt.gemm %[[X]], %[[W1]], %[[H1]], %[[ST]] {candidate = "tiled", transpose_b = true}
// CHECK: %[[H2:.*]] = kw_rt.alloc %[[ST]] : (!kw_rt.stream) -> <tensor<128x256xf32>>
// CHECK: kw_rt.bias_add %[[H1]], %[[B1]], %[[H2]], %[[ST]]
// CHECK: %[[H3:.*]] = kw_rt.alloc %[[ST]] : (!kw_rt.stream) -> <tensor<128x256xf32>>
// CHECK: kw_rt.relu %[[H2]], %[[H3]], %[[ST]]
// CHECK: %[[W2:.*]] = kw_rt.get_weight %[[WT]] {name = "w2"}
// CHECK: %[[B2:.*]] = kw_rt.get_weight %[[WT]] {name = "b2"}
// CHECK: %[[Y1:.*]] = kw_rt.alloc %[[ST]] : (!kw_rt.stream) -> <tensor<128x64xf32>>
// CHECK: kw_rt.gemm %[[H3]], %[[W2]], %[[Y1]], %[[ST]] {candidate = "tiled", transpose_b = true}
// CHECK: kw_rt.bias_add %[[Y1]], %[[B2]], %[[OUT]], %[[ST]]
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: kw_rt.dealloc %[[Y1]], %[[ST]]
// CHECK: kw_rt.dealloc %[[H3]], %[[ST]]
// CHECK: kw_rt.dealloc %[[H2]], %[[ST]]
// CHECK: kw_rt.dealloc %[[H1]], %[[ST]]
// CHECK: return %[[ZERO]] : i32

module {
	kw.weight @w1 : tensor<256x128xf32> {layout = "NK", source = "w1", transform = "none"}
	kw.weight @b1 : tensor<256xf32> {layout = "1D", source = "b1", transform = "none"}
	kw.weight @w2 : tensor<64x256xf32> {layout = "NK", source = "w2", transform = "none"}
	kw.weight @b2 : tensor<64xf32> {layout = "1D", source = "b2", transform = "none"}

	func.func @forward(%x: tensor<128x128xf32>) -> tensor<128x64xf32> {
		%w1 = kw.get_weight @w1 : tensor<256x128xf32>
		%b1 = kw.get_weight @b1 : tensor<256xf32>
		%h1 = kw.matmul %x, %w1 {transpose_b = true} : (tensor<128x128xf32>, tensor<256x128xf32>) -> tensor<128x256xf32>
		%h2 = kw.bias_add %h1, %b1 : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
		%h3 = kw.relu %h2 : tensor<128x256xf32> -> tensor<128x256xf32>

		%w2 = kw.get_weight @w2 : tensor<64x256xf32>
		%b2 = kw.get_weight @b2 : tensor<64xf32>
		%y1 = kw.matmul %h3, %w2 {transpose_b = true} : (tensor<128x256xf32>, tensor<64x256xf32>) -> tensor<128x64xf32>
		%y2 = kw.bias_add %y1, %b2 : (tensor<128x64xf32>, tensor<64xf32>) -> tensor<128x64xf32>
		return %y2 : tensor<128x64xf32>
	}
}
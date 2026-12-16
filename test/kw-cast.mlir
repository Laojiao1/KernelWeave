// RUN: %kw_opt %s --split-input-file --verify-diagnostics
// RUN: %kw_opt %s --split-input-file --canonicalize | %filecheck %s

// 1. 合法跨精度转换（f32->f16 与 f16->f32）及非恒等链保留
module {
	// CHECK-LABEL: func.func @keep_lossy_roundtrip
	// CHECK: %[[H:.*]] = kw.cast %arg0 : tensor<128x256xf32> -> tensor<128x256xf16>
	// CHECK: %[[F:.*]] = kw.cast %[[H]] : tensor<128x256xf16> -> tensor<128x256xf32>
	// CHECK: return %[[F]]
	func.func @keep_lossy_roundtrip(%x: tensor<128x256xf32>) -> tensor<128x256xf32> {
		%h = kw.cast %x : tensor<128x256xf32> -> tensor<128x256xf16>
		%f = kw.cast %h : tensor<128x256xf16> -> tensor<128x256xf32>
		return %f : tensor<128x256xf32>
	}

	// CHECK-LABEL: func.func @cancel_identity_cast
	// CHECK-NOT: kw.cast
	// CHECK: return %arg0 : tensor<16x32xf16>
	func.func @cancel_identity_cast(%x: tensor<16x32xf16>) -> tensor<16x32xf16> {
		%y = kw.cast %x : tensor<16x32xf16> -> tensor<16x32xf16>
		return %y : tensor<16x32xf16>
	}
}
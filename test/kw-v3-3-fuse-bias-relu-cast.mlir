// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-fuse-bias-relu-cast | %filecheck %s --check-prefix=FUSE3
// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-fuse-bias-relu --kw-fuse-bias-relu-cast | %filecheck %s --check-prefix=FUSE2
// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-fuse-bias-relu-cast --kw-lower-to-rt --kw-plan-memory=mode=reuse | %filecheck %s --check-prefix=RT
// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-fuse-bias-relu-cast --kw-lower-to-rt --kw-plan-memory=mode=reuse --kw-lower-to-llvm | %mlir_translate --mlir-to-llvmir --split-input-file | %filecheck %s --check-prefix=LLVMIR

// 场景 1：末层 BiasAdd -> ReLU -> Cast(f32->f16) 一步直融 / 二次融合，直写外部 %out 且零 alloc
module {
	// FUSE3-LABEL: func.func @terminal_fuse_bias_relu_cast
	// FUSE3-NOT: kw.bias_add
	// FUSE3-NOT: kw.relu
	// FUSE3-NOT: kw.bias_relu
	// FUSE3-NOT: kw.cast
	// FUSE3: %[[Y:[a-zA-Z0-9_]+]] = kw.bias_relu_cast %arg0, %{{.*}} : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf16>
	// FUSE3: return %[[Y]]

	// FUSE2-LABEL: func.func @terminal_fuse_bias_relu_cast
	// FUSE2-NOT: kw.bias_add
	// FUSE2-NOT: kw.relu
	// FUSE2-NOT: kw.bias_relu
	// FUSE2-NOT: kw.cast
	// FUSE2: %[[Y:[a-zA-Z0-9_]+]] = kw.bias_relu_cast %arg0, %{{.*}} : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf16>
	// FUSE2: return %[[Y]]

	// RT-LABEL: func.func @terminal_fuse_bias_relu_cast(
	// RT-SAME: %[[X:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<128x256xf32>>,
	// RT-SAME: %[[OUT:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<128x256xf16>>,
	// RT-SAME: %[[WT:[a-zA-Z0-9_]+]]: !kw_rt.weight_table,
	// RT-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// RT-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// RT-SAME: kw.workspace_bytes = 0 : i64
	// RT-NOT: kw_rt.alloc
	// RT-NOT: kw_rt.workspace_view
	// RT: kw_rt.bias_relu_cast %[[X]], %{{.*}}, %[[OUT]], %[[ST]]
	// RT-NOT: kw_rt.dealloc

	// LLVMIR-LABEL: define internal i32 @terminal_fuse_bias_relu_cast(
	// LLVMIR-NOT: @kw_rt_bias_relu(
	// LLVMIR-NOT: @kw_rt_cast(
	// LLVMIR: call i32 @kw_rt_bias_relu_cast(
	// LLVMIR-LABEL: define i32 @kw_model_forward(

	kw.weight @b : tensor<256xf32> {layout = "1D", source = "b", transform = "none"}

	func.func @terminal_fuse_bias_relu_cast(%x: tensor<128x256xf32>) -> tensor<128x256xf16> {
		%b = kw.get_weight @b : tensor<256xf32>
		%h = kw.bias_add %x, %b : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
		%r = kw.relu %h : tensor<128x256xf32> -> tensor<128x256xf32>
		%y = kw.cast %r : tensor<128x256xf32> -> tensor<128x256xf16>
		return %y : tensor<128x256xf16>
	}
}

// -----

// 场景 2：模拟 fp16_mlp_128 —— 消除 128 KiB 中间 FP32 缓冲，PlanMemoryPass 零改动将 Workspace 从 262144 压到 196608
module {
	// FUSE3-LABEL: func.func @fp16_mlp_128_fused
	// FUSE3: kw.bias_relu_cast
	// FUSE3-NOT: kw.cast

	// FUSE2-LABEL: func.func @fp16_mlp_128_fused
	// FUSE2: kw.bias_relu_cast
	// FUSE2-NOT: kw.cast

	// RT-LABEL: func.func @fp16_mlp_128_fused(
	// RT-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// RT-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// RT-SAME: kw.workspace_bytes = 196608 : i64
	// RT-NOT: kw_rt.alloc
	// RT-NOT: kw_rt.dealloc
	// RT: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf32>>
	// RT: kw_rt.workspace_view %[[WS]] {offset = 131072 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf16>>
	// RT: kw_rt.bias_relu_cast
	// RT: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<128x64xf32>>

	// LLVMIR-LABEL: define internal i32 @fp16_mlp_128_fused(
	// LLVMIR: call i32 @kw_rt_bias_relu_cast(
	// LLVMIR-NOT: @kw_rt_bias_relu(
	// LLVMIR-NOT: @kw_rt_cast(
	// LLVMIR-LABEL: define i32 @kw_model_forward(

	kw.weight @w1 : tensor<256x128xf16> {layout = "NK", source = "w1", transform = "none"}
	kw.weight @b1 : tensor<256xf32> {layout = "1D", source = "b1", transform = "none"}
	kw.weight @w2 : tensor<64x256xf16> {layout = "NK", source = "w2", transform = "none"}
	kw.weight @b2 : tensor<64xf32> {layout = "1D", source = "b2", transform = "none"}

	func.func @fp16_mlp_128_fused(%x: tensor<128x128xf16>) -> tensor<128x64xf32> {
		%w1 = kw.get_weight @w1 : tensor<256x128xf16>
		%b1 = kw.get_weight @b1 : tensor<256xf32>
		%h1 = kw.matmul %x, %w1 {transpose_b = true} : (tensor<128x128xf16>, tensor<256x128xf16>) -> tensor<128x256xf32>
		%h2 = kw.bias_add %h1, %b1 : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
		%h3 = kw.relu %h2 : tensor<128x256xf32> -> tensor<128x256xf32>
		%h3_f16 = kw.cast %h3 : tensor<128x256xf32> -> tensor<128x256xf16>
		%w2 = kw.get_weight @w2 : tensor<64x256xf16>
		%b2 = kw.get_weight @b2 : tensor<64xf32>
		%y1 = kw.matmul %h3_f16, %w2 {transpose_b = true} : (tensor<128x256xf16>, tensor<64x256xf16>) -> tensor<128x64xf32>
		%y2 = kw.bias_add %y1, %b2 : (tensor<128x64xf32>, tensor<64xf32>) -> tensor<128x64xf32>
		return %y2 : tensor<128x64xf32>
	}
}

// -----

// 场景 3：多消费者保护 —— %r 同时被 kw.cast 和 return 消费，绝不融进 bias_relu_cast
module {
	// FUSE3-LABEL: func.func @multi_use_no_fuse
	// FUSE3: kw.bias_add
	// FUSE3: kw.relu
	// FUSE3: kw.cast
	// FUSE3-NOT: kw.bias_relu_cast

	// FUSE2-LABEL: func.func @multi_use_no_fuse
	// FUSE2: kw.bias_relu
	// FUSE2: kw.cast
	// FUSE2-NOT: kw.bias_relu_cast

	kw.weight @b : tensor<64xf32> {layout = "1D", source = "b", transform = "none"}

	func.func @multi_use_no_fuse(%x: tensor<32x64xf32>) -> (tensor<32x64xf32>, tensor<32x64xf16>) {
		%b = kw.get_weight @b : tensor<64xf32>
		%h = kw.bias_add %x, %b : (tensor<32x64xf32>, tensor<64xf32>) -> tensor<32x64xf32>
		%r = kw.relu %h : tensor<32x64xf32> -> tensor<32x64xf32>
		%y = kw.cast %r : tensor<32x64xf32> -> tensor<32x64xf16>
		return %r, %y : tensor<32x64xf32>, tensor<32x64xf16>
	}
}

// -----

// 场景 4：非 f32->f16 恒等 cast 不会被融合为 bias_relu_cast
module {
	// FUSE3-LABEL: func.func @identity_cast_no_fuse
	// FUSE3-NOT: kw.bias_relu_cast
	// FUSE3: kw.cast

	// FUSE2-LABEL: func.func @identity_cast_no_fuse
	// FUSE2-NOT: kw.bias_relu_cast
	// FUSE2: kw.bias_relu
	// FUSE2: kw.cast

	kw.weight @b : tensor<64xf32> {layout = "1D", source = "b", transform = "none"}

	func.func @identity_cast_no_fuse(%x: tensor<32x64xf32>) -> tensor<32x64xf32> {
		%b = kw.get_weight @b : tensor<64xf32>
		%h = kw.bias_add %x, %b : (tensor<32x64xf32>, tensor<64xf32>) -> tensor<32x64xf32>
		%r = kw.relu %h : tensor<32x64xf32> -> tensor<32x64xf32>
		%y = kw.cast %r : tensor<32x64xf32> -> tensor<32x64xf32>
		return %y : tensor<32x64xf32>
	}
}
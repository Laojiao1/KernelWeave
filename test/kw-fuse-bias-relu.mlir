// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-fuse-bias-relu | %filecheck %s --check-prefix=FUSE
// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-fuse-bias-relu --kw-lower-to-rt | %filecheck %s --check-prefix=RT
// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-fuse-bias-relu --kw-lower-to-rt --kw-lower-to-llvm | %mlir_translate --mlir-to-llvmir --split-input-file | %filecheck %s --check-prefix=LLVMIR

// 场景 1：BiasAdd -> ReLU -> Cast 只融合前两者，保留独立 Cast，且中间显存由 2 块减为 1 块
module {
	// FUSE-LABEL: func.func @fuse_preserve_cast
	// FUSE: %[[BR:[a-zA-Z0-9_]+]] = kw.bias_relu %arg0, %{{.*}} : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
	// FUSE-NOT: kw.bias_add
	// FUSE-NOT: kw.relu
	// FUSE: %[[C:[a-zA-Z0-9_]+]] = kw.cast %[[BR]] : tensor<128x256xf32> -> tensor<128x256xf16>
	// FUSE: return %[[C]]

	// RT-LABEL: func.func @fuse_preserve_cast(
	// RT-SAME: %[[X:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<128x256xf32>>,
	// RT-SAME: %[[OUT:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<128x256xf16>>,
	// RT-SAME: %[[WT:[a-zA-Z0-9_]+]]: !kw_rt.weight_table,
	// RT-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// RT-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// RT: %[[B:[a-zA-Z0-9_]+]] = kw_rt.get_weight %[[WT]] {name = "b"} : (!kw_rt.weight_table) -> <tensor<256xf32>>
	// RT: %[[TMP:[a-zA-Z0-9_]+]] = kw_rt.alloc %[[ST]] : (!kw_rt.stream) -> <tensor<128x256xf32>>
	// RT: kw_rt.bias_relu %[[X]], %[[B]], %[[TMP]], %[[ST]] : (<tensor<128x256xf32>>, <tensor<256xf32>>, <tensor<128x256xf32>>, !kw_rt.stream)
	// RT-NOT: kw_rt.alloc
	// RT-NOT: kw_rt.bias_add
	// RT-NOT: kw_rt.relu
	// RT: kw_rt.cast %[[TMP]], %[[OUT]], %[[ST]] : (<tensor<128x256xf32>>, <tensor<128x256xf16>>, !kw_rt.stream)
	// RT: kw_rt.dealloc %[[TMP]], %[[ST]] : (<tensor<128x256xf32>>, !kw_rt.stream)

	// LLVMIR-LABEL: define internal i32 @fuse_preserve_cast(
	// LLVMIR: call i32 @kw_rt_alloc(
	// LLVMIR-NOT: @kw_rt_bias_add
	// LLVMIR-NOT: @kw_rt_relu
	// LLVMIR: call i32 @kw_rt_bias_relu(
	// LLVMIR: call i32 @kw_rt_cast(
	// LLVMIR: call i32 @kw_rt_free(
	// LLVMIR-LABEL: define i32 @kw_model_forward(

	kw.weight @b : tensor<256xf32> {layout = "1D", source = "b", transform = "none"}

	func.func @fuse_preserve_cast(%x: tensor<128x256xf32>) -> tensor<128x256xf16> {
		%b = kw.get_weight @b : tensor<256xf32>
		%h = kw.bias_add %x, %b : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
		%r = kw.relu %h : tensor<128x256xf32> -> tensor<128x256xf32>
		%y = kw.cast %r : tensor<128x256xf32> -> tensor<128x256xf16>
		return %y : tensor<128x256xf16>
	}
}

// -----

// 场景 2：多消费者保护 —— %h 同时被 kw.relu 和 return 使用，绝不融合
module {
	// FUSE-LABEL: func.func @multi_use_no_fuse
	// FUSE: kw.bias_add
	// FUSE: kw.relu
	// FUSE-NOT: kw.bias_relu

	// RT-LABEL: func.func @multi_use_no_fuse(
	// RT: kw_rt.bias_add
	// RT: kw_rt.relu
	// RT-NOT: kw_rt.bias_relu

	// LLVMIR-LABEL: define internal i32 @multi_use_no_fuse(
	// LLVMIR: call i32 @kw_rt_bias_add(
	// LLVMIR: call i32 @kw_rt_relu(
	// LLVMIR-NOT: @kw_rt_bias_relu
	// LLVMIR-LABEL: define i32 @kw_model_forward(

	kw.weight @b : tensor<64xf32> {layout = "1D", source = "b", transform = "none"}

	func.func @multi_use_no_fuse(%x: tensor<32x64xf32>) -> (tensor<32x64xf32>, tensor<32x64xf32>) {
		%b = kw.get_weight @b : tensor<64xf32>
		%h = kw.bias_add %x, %b : (tensor<32x64xf32>, tensor<64xf32>) -> tensor<32x64xf32>
		%r = kw.relu %h : tensor<32x64xf32> -> tensor<32x64xf32>
		return %h, %r : tensor<32x64xf32>, tensor<32x64xf32>
	}
}

// -----

// 场景 3：末层 BiasAdd -> ReLU -> return 直接写入外部输出缓冲 %out，零 alloc / 零 dealloc
module {
	// FUSE-LABEL: func.func @terminal_bias_relu
	// FUSE: %[[Y:[a-zA-Z0-9_]+]] = kw.bias_relu
	// FUSE-NOT: kw.bias_add
	// FUSE-NOT: kw.relu
	// FUSE: return %[[Y]]

	// RT-LABEL: func.func @terminal_bias_relu(
	// RT-SAME: %[[X:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<37x259xf32>>,
	// RT-SAME: %[[OUT:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<37x259xf32>>,
	// RT-SAME: %[[WT:[a-zA-Z0-9_]+]]: !kw_rt.weight_table,
	// RT-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// RT-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// RT-NOT: kw_rt.alloc
	// RT: %[[B:[a-zA-Z0-9_]+]] = kw_rt.get_weight %[[WT]] {name = "b"} : (!kw_rt.weight_table) -> <tensor<259xf32>>
	// RT: kw_rt.bias_relu %[[X]], %[[B]], %[[OUT]], %[[ST]] : (<tensor<37x259xf32>>, <tensor<259xf32>>, <tensor<37x259xf32>>, !kw_rt.stream)
	// RT-NOT: kw_rt.dealloc

	// LLVMIR-LABEL: define internal i32 @terminal_bias_relu(
	// LLVMIR-NOT: @kw_rt_alloc
	// LLVMIR: call i32 @kw_rt_bias_relu(
	// LLVMIR-NOT: @kw_rt_free
	// LLVMIR-LABEL: define i32 @kw_model_forward(

	kw.weight @b : tensor<259xf32> {layout = "1D", source = "b", transform = "none"}

	func.func @terminal_bias_relu(%x: tensor<37x259xf32>) -> tensor<37x259xf32> {
		%b = kw.get_weight @b : tensor<259xf32>
		%h = kw.bias_add %x, %b : (tensor<37x259xf32>, tensor<259xf32>) -> tensor<37x259xf32>
		%r = kw.relu %h : tensor<37x259xf32> -> tensor<37x259xf32>
		return %r : tensor<37x259xf32>
	}
}
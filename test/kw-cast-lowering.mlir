// RUN: %kw_opt %s --split-input-file --kw-verify-graph --canonicalize --kw-lower-to-rt | %filecheck %s --check-prefix=RT
// RUN: %kw_opt %s --split-input-file --kw-verify-graph --canonicalize --kw-lower-to-rt --kw-lower-to-llvm | %mlir_translate --mlir-to-llvmir --split-input-file | %filecheck %s --check-prefix=LLVMIR

// 用例 1：f32 -> f16 -> return 复用外部输出缓冲，不申请中间显存
module {
	// RT-LABEL: func.func @forward(
	// RT-SAME: %[[IN:.*]]: !kw_rt.buffer<tensor<16x32xf32>>,
	// RT-SAME: %[[OUT:.*]]: !kw_rt.buffer<tensor<16x32xf16>>,
	// RT-SAME: %[[WT:.*]]: !kw_rt.weight_table,
	// RT-SAME: %[[WS:.*]]: !kw_rt.workspace,
	// RT-SAME: %[[ST:.*]]: !kw_rt.stream) -> i32
	// RT-NOT: kw_rt.alloc
	// RT: kw_rt.cast %[[IN]], %[[OUT]], %[[ST]] : (<tensor<16x32xf32>>, <tensor<16x32xf16>>, !kw_rt.stream)
	// RT: return
	// LLVMIR-DAG: declare i32 @kw_rt_cast(ptr, ptr, ptr)
	// LLVMIR-LABEL: define internal i32 @forward(
	// LLVMIR: call i32 @kw_rt_cast(
	// LLVMIR-LABEL: define i32 @kw_model_forward(
	func.func @forward(%x: tensor<16x32xf32>) -> tensor<16x32xf16> {
		%y = kw.cast %x : tensor<16x32xf32> -> tensor<16x32xf16>
		return %y : tensor<16x32xf16>
	}
}

// -----

// 用例 2：f32 -> f32 -> return 经 --canonicalize 消除恒等 Cast 后，由 ReturnOpLowering 自动补同类型拷贝
module {
	// RT-LABEL: func.func @forward(
	// RT-SAME: %[[IN:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<16x32xf32>>,
	// RT-SAME: %[[OUT:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<16x32xf32>>,
	// RT-SAME: %[[WT:[a-zA-Z0-9_]+]]: !kw_rt.weight_table,
	// RT-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// RT-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// RT-NOT: kw_rt.alloc
	// RT: kw_rt.cast %[[IN]], %[[OUT]], %[[ST]] : (<tensor<16x32xf32>>, <tensor<16x32xf32>>, !kw_rt.stream)
	// RT: return
	// LLVMIR-LABEL: define internal i32 @forward(
	// LLVMIR: call i32 @kw_rt_cast(
	func.func @forward(%x: tensor<16x32xf32>) -> tensor<16x32xf32> {
		%y = kw.cast %x : tensor<16x32xf32> -> tensor<16x32xf32>
		return %y : tensor<16x32xf32>
	}
}
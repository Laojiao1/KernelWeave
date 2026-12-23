// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-prepack-weights --canonicalize --symbol-dce --kw-dispatch-gemm --kw-lower-to-rt --kw-plan-memory=mode=reuse | %filecheck %s --check-prefix=RT
// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-prepack-weights --canonicalize --symbol-dce --kw-dispatch-gemm --kw-lower-to-rt --kw-plan-memory=mode=reuse --kw-lower-to-llvm | %mlir_translate --mlir-to-llvmir --split-input-file | %filecheck %s --check-prefix=LLVMIR

// 用例 1：未开启融合时，kw.silu 与 kw.mul 独立降级；终结 kw_rt.mul 直写 %out。
// 缓冲：silu 结果 16*64*4 = 4096 B（256B 对齐），总 Workspace = 4096 B。
module {
	// RT-LABEL: func.func @forward(
	// RT-SAME: %[[GATE:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<16x64xf32>>,
	// RT-SAME: %[[UP:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<16x64xf32>>,
	// RT-SAME: %[[OUT:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<16x64xf32>>,
	// RT-SAME: %[[WT:[a-zA-Z0-9_]+]]: !kw_rt.weight_table,
	// RT-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// RT-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// RT-SAME: kw.workspace_bytes = 4096 : i64
	// RT: %[[TMP:[a-zA-Z0-9_]+]] = kw_rt.workspace_view %[[WS]] {offset = 0 : i64}
	// RT: kw_rt.silu %[[GATE]], %[[TMP]], %[[ST]]
	// RT: kw_rt.mul %[[TMP]], %[[UP]], %[[OUT]], %[[ST]]
	// RT-NOT: kw_rt.cast
	// RT: return

	// LLVMIR-DAG: declare i32 @kw_rt_silu(ptr, ptr, ptr)
	// LLVMIR-DAG: declare i32 @kw_rt_mul(ptr, ptr, ptr, ptr)
	// LLVMIR-LABEL: define internal i32 @forward(
	// LLVMIR: call i32 @kw_rt_silu(
	// LLVMIR: call i32 @kw_rt_mul(
	// LLVMIR-LABEL: define i32 @kw_model_forward(
	// LLVMIR: icmp slt i64 %{{.*}}, 4096
	func.func @forward(%gate: tensor<16x64xf32>, %up: tensor<16x64xf32>) -> tensor<16x64xf32> {
		%s = kw.silu %gate : tensor<16x64xf32> -> tensor<16x64xf32>
		%y = kw.mul %s, %up : (tensor<16x64xf32>, tensor<16x64xf32>) -> tensor<16x64xf32>
		return %y : tensor<16x64xf32>
	}
}

// -----

// 用例 2：FP16 Linear -> Cast(f32->f16) -> Softmax(f16)；终结 kw_rt.softmax 直写 %out。
// 缓冲：gemm 64*128*4 = 32768 B（offset 0），h16 64*128*2 = 16384 B（offset 32768），总 Workspace = 49152 B。
module {
	// RT-LABEL: func.func @forward(
	// RT-SAME: %[[IN:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<64x128xf16>>,
	// RT-SAME: %[[OUT:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<64x128xf16>>,
	// RT-SAME: %[[WT:[a-zA-Z0-9_]+]]: !kw_rt.weight_table,
	// RT-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// RT-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// RT-SAME: kw.workspace_bytes = 49152 : i64
	// RT: %[[G:[a-zA-Z0-9_]+]] = kw_rt.workspace_view %[[WS]] {offset = 0 : i64}
	// RT: kw_rt.gemm
	// RT: %[[H:[a-zA-Z0-9_]+]] = kw_rt.workspace_view %[[WS]] {offset = 32768 : i64}
	// RT: kw_rt.cast %[[G]], %[[H]], %[[ST]]
	// RT: kw_rt.softmax %[[H]], %[[OUT]], %[[ST]]
	// RT-NOT: kw_rt.cast
	// RT: return

	// LLVMIR-DAG: declare i32 @kw_rt_gemm(ptr, ptr, ptr, i32, i32, ptr)
	// LLVMIR-DAG: declare i32 @kw_rt_cast(ptr, ptr, ptr)
	// LLVMIR-DAG: declare i32 @kw_rt_softmax(ptr, ptr, ptr)
	// LLVMIR-LABEL: define internal i32 @forward(
	// LLVMIR: call i32 @kw_rt_gemm(
	// LLVMIR: call i32 @kw_rt_cast(
	// LLVMIR: call i32 @kw_rt_softmax(
	// LLVMIR-LABEL: define i32 @kw_model_forward(
	// LLVMIR: icmp slt i64 %{{.*}}, 49152
	kw.weight @w_sm : tensor<128x128xf16> {layout = "NK", transform = "none"}

	func.func @forward(%x: tensor<64x128xf16>) -> tensor<64x128xf16> {
		%w = kw.get_weight @w_sm : tensor<128x128xf16>
		%logits = kw.matmul %x, %w {transpose_b = true} : (tensor<64x128xf16>, tensor<128x128xf16>) -> tensor<64x128xf32>
		%logits16 = kw.cast %logits : tensor<64x128xf32> -> tensor<64x128xf16>
		%probs = kw.softmax %logits16 : tensor<64x128xf16> -> tensor<64x128xf16>
		return %probs : tensor<64x128xf16>
	}
}
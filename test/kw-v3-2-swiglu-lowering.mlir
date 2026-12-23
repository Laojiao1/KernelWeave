// RUN: %kw_opt %s --kw-verify-graph --kw-prepack-weights --canonicalize --symbol-dce --kw-fuse-silu-mul --kw-dispatch-gemm --kw-lower-to-rt --kw-plan-memory=mode=linear | %filecheck %s --check-prefix=LINEAR
// RUN: %kw_opt %s --kw-verify-graph --kw-prepack-weights --canonicalize --symbol-dce --kw-fuse-silu-mul --kw-dispatch-gemm --kw-lower-to-rt --kw-plan-memory=mode=reuse | %filecheck %s --check-prefix=REUSE
// RUN: %kw_opt %s --kw-verify-graph --kw-prepack-weights --canonicalize --symbol-dce --kw-fuse-silu-mul --kw-dispatch-gemm --kw-lower-to-rt --kw-plan-memory=mode=reuse --kw-lower-to-llvm | %mlir_translate --mlir-to-llvmir | %filecheck %s --check-prefix=LLVMIR

// 验证重点：PlanMemoryPass 零改动处理并行分支（gate 与 up 不重叠）、融合后 silu_mul 与残差升精度 x32。
// LINEAR-LABEL: func.func @forward(
// LINEAR-SAME: kw.workspace_bytes = 589824 : i64
// LINEAR-NOT: kw_rt.alloc
// LINEAR-NOT: kw_rt.dealloc
// LINEAR: kw_rt.workspace_view %{{[a-zA-Z0-9_]+}} {offset = 0 : i64}
// LINEAR: kw_rt.workspace_view %{{[a-zA-Z0-9_]+}} {offset = 131072 : i64}
// LINEAR: kw_rt.workspace_view %{{[a-zA-Z0-9_]+}} {offset = 262144 : i64}
// LINEAR: kw_rt.workspace_view %{{[a-zA-Z0-9_]+}} {offset = 393216 : i64}
// LINEAR: kw_rt.workspace_view %{{[a-zA-Z0-9_]+}} {offset = 458752 : i64}
// LINEAR: kw_rt.workspace_view %{{[a-zA-Z0-9_]+}} {offset = 524288 : i64}

// REUSE-LABEL: func.func @forward(
// REUSE-SAME: %[[IN:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<128x128xf16>>,
// REUSE-SAME: %[[OUT:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<128x128xf32>>,
// REUSE-SAME: %[[WT:[a-zA-Z0-9_]+]]: !kw_rt.weight_table,
// REUSE-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
// REUSE-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
// REUSE-SAME: kw.workspace_bytes = 393216 : i64
// REUSE-NOT: kw_rt.alloc
// REUSE-NOT: kw_rt.dealloc
// REUSE: %[[GATE:[a-zA-Z0-9_]+]] = kw_rt.workspace_view %[[WS]] {offset = 0 : i64}
// REUSE: %[[UP:[a-zA-Z0-9_]+]] = kw_rt.workspace_view %[[WS]] {offset = 131072 : i64}
// REUSE: %[[SM:[a-zA-Z0-9_]+]] = kw_rt.workspace_view %[[WS]] {offset = 262144 : i64}
// REUSE: kw_rt.silu_mul %[[GATE]], %[[UP]], %[[SM]], %[[ST]]
// REUSE: %[[H16:[a-zA-Z0-9_]+]] = kw_rt.workspace_view %[[WS]] {offset = 0 : i64}
// REUSE: %[[DOWN:[a-zA-Z0-9_]+]] = kw_rt.workspace_view %[[WS]] {offset = 65536 : i64}
// REUSE: %[[X32:[a-zA-Z0-9_]+]] = kw_rt.workspace_view %[[WS]] {offset = 0 : i64}
// REUSE: kw_rt.add %[[X32]], %[[DOWN]], %[[OUT]], %[[ST]]
// REUSE-NOT: kw_rt.cast
// REUSE: return

// LLVMIR-NOT: @kw_rt_alloc
// LLVMIR-NOT: @kw_rt_free
// LLVMIR-DAG: declare i32 @kw_rt_gemm(ptr, ptr, ptr, i32, i32, ptr)
// LLVMIR-DAG: declare i32 @kw_rt_silu_mul(ptr, ptr, ptr, ptr)
// LLVMIR-DAG: declare i32 @kw_rt_cast(ptr, ptr, ptr)
// LLVMIR-DAG: declare i32 @kw_rt_add(ptr, ptr, ptr, ptr)
// LLVMIR-LABEL: define internal i32 @forward(
// LLVMIR: getelementptr i8, ptr %{{.*}}, i64 131072
// LLVMIR: getelementptr i8, ptr %{{.*}}, i64 262144
// LLVMIR: call i32 @kw_rt_silu_mul(
// LLVMIR: getelementptr i8, ptr %{{.*}}, i64 65536
// LLVMIR: call i32 @kw_rt_add(
// LLVMIR-LABEL: define i32 @kw_model_forward(
// LLVMIR: icmp slt i64 %{{.*}}, 393216

module {
	kw.weight @w_gate : tensor<256x128xf16> {layout = "NK", transform = "none"}
	kw.weight @w_up   : tensor<256x128xf16> {layout = "NK", transform = "none"}
	kw.weight @w_down : tensor<128x256xf16> {layout = "NK", transform = "none"}

	func.func @forward(%x: tensor<128x128xf16>) -> tensor<128x128xf32> {
		%wg = kw.get_weight @w_gate : tensor<256x128xf16>
		%gate = kw.matmul %x, %wg {transpose_b = true} : (tensor<128x128xf16>, tensor<256x128xf16>) -> tensor<128x256xf32>
		%wu = kw.get_weight @w_up : tensor<256x128xf16>
		%up = kw.matmul %x, %wu {transpose_b = true} : (tensor<128x128xf16>, tensor<256x128xf16>) -> tensor<128x256xf32>
		%g_silu = kw.silu %gate : tensor<128x256xf32> -> tensor<128x256xf32>
		%h = kw.mul %g_silu, %up : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
		%h16 = kw.cast %h : tensor<128x256xf32> -> tensor<128x256xf16>
		%wd = kw.get_weight @w_down : tensor<128x256xf16>
		%down = kw.matmul %h16, %wd {transpose_b = true} : (tensor<128x256xf16>, tensor<128x256xf16>) -> tensor<128x128xf32>
		%x32 = kw.cast %x : tensor<128x128xf16> -> tensor<128x128xf32>
		%y = kw.add %x32, %down : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
		return %y : tensor<128x128xf32>
	}
}
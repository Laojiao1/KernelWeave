// RUN: %kw_opt %s --split-input-file --kw-plan-memory=mode=linear | %filecheck %s --check-prefix=LINEAR
// RUN: %kw_opt %s --split-input-file --kw-plan-memory=mode=reuse | %filecheck %s --check-prefix=REUSE
// RUN: %kw_opt %s --split-input-file --kw-plan-memory=mode=reuse --kw-lower-to-llvm | %filecheck %s --check-prefix=LLVM

// 场景 1：链式视图防覆盖（%a -> %v1 -> %v2 跨越 %b 的分配与写入，%a 与 %b 不得共享偏移）
module {
	// LINEAR-LABEL: func.func @chained_view_overlap(
	// LINEAR-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// LINEAR-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// LINEAR-SAME: kw.workspace_bytes = 16384 : i64
	// LINEAR: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<2x16x64xf32>>
	// LINEAR: kw_rt.workspace_view %[[WS]] {offset = 8192 : i64} : (!kw_rt.workspace) -> <tensor<32x64xf32>>

	// REUSE-LABEL: func.func @chained_view_overlap(
	// REUSE-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// REUSE-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// REUSE-SAME: kw.workspace_bytes = 16384 : i64
	// REUSE-NOT: kw_rt.alloc
	// REUSE-NOT: kw_rt.dealloc
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<2x16x64xf32>>
	// REUSE: kw_rt.reshape_view
	// REUSE: kw_rt.reshape_view
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 8192 : i64} : (!kw_rt.workspace) -> <tensor<32x64xf32>>

	// LLVM-NOT: kw_rt.
	// LLVM-NOT: @kw_rt_alloc
	// LLVM-NOT: @kw_rt_free
	// LLVM-LABEL: llvm.func internal @chained_view_overlap(
	// LLVM: %[[OFF:[a-zA-Z0-9_]+]] = llvm.mlir.constant(8192 : i64) : i64
	// LLVM: llvm.getelementptr %{{[a-zA-Z0-9_]+}}[%[[OFF]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
	func.func @chained_view_overlap(%x: !kw_rt.buffer<tensor<2x16x64xf32>>, %out: !kw_rt.buffer<tensor<32x64xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> i32 attributes {kw.num_inputs = 1 : i32, kw.num_outputs = 1 : i32, kw.workspace_bytes = 0 : i64} {
		%x2d = kw_rt.reshape_view %x : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<32x64xf32>>
		%a = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<2x16x64xf32>>
		kw_rt.relu %x, %a, %st : (<tensor<2x16x64xf32>>, <tensor<2x16x64xf32>>, !kw_rt.stream)
		%v1 = kw_rt.reshape_view %a : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<2x16x2x32xf32>>
		%v2 = kw_rt.reshape_view %v1 : (!kw_rt.buffer<tensor<2x16x2x32xf32>>) -> <tensor<32x64xf32>>
		%b = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<32x64xf32>>
		kw_rt.silu %x2d, %b, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		kw_rt.add %v2, %b, %out, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		%c0 = arith.constant 0 : i32
		kw_rt.dealloc %b, %st : (<tensor<32x64xf32>>, !kw_rt.stream)
		kw_rt.dealloc %a, %st : (<tensor<2x16x64xf32>>, !kw_rt.stream)
		return %c0 : i32
	}
}

// -----

// 场景 2：同一根缓冲扇出双视图 + 死亡缓冲安全复用
// %a 受晚消费的 %v2 保护始终占 offset 0；%b 在 %c 消费完 %b2d 后死亡，由 %d 安全复用 offset 8192。
module {
	// LINEAR-LABEL: func.func @fanout_view_and_reuse(
	// LINEAR-SAME: kw.workspace_bytes = 32768 : i64

	// REUSE-LABEL: func.func @fanout_view_and_reuse(
	// REUSE-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// REUSE-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// REUSE-SAME: kw.workspace_bytes = 24576 : i64
	// REUSE-NOT: kw_rt.alloc
	// REUSE-NOT: kw_rt.dealloc
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<2x16x64xf32>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 8192 : i64} : (!kw_rt.workspace) -> <tensor<2x16x2x32xf32>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 16384 : i64} : (!kw_rt.workspace) -> <tensor<32x64xf32>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 8192 : i64} : (!kw_rt.workspace) -> <tensor<32x64xf32>>

	// LLVM-NOT: kw_rt.
	// LLVM-NOT: @kw_rt_alloc
	// LLVM-NOT: @kw_rt_free
	// LLVM-LABEL: llvm.func internal @fanout_view_and_reuse(
	func.func @fanout_view_and_reuse(%x: !kw_rt.buffer<tensor<2x16x64xf32>>, %out: !kw_rt.buffer<tensor<32x64xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> i32 attributes {kw.num_inputs = 1 : i32, kw.num_outputs = 1 : i32, kw.workspace_bytes = 0 : i64} {
		%a = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<2x16x64xf32>>
		kw_rt.relu %x, %a, %st : (<tensor<2x16x64xf32>>, <tensor<2x16x64xf32>>, !kw_rt.stream)
		%v1 = kw_rt.reshape_view %a : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<2x16x2x32xf32>>
		%v2 = kw_rt.reshape_view %a : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<32x64xf32>>
		%b = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<2x16x2x32xf32>>
		kw_rt.silu %v1, %b, %st : (<tensor<2x16x2x32xf32>>, <tensor<2x16x2x32xf32>>, !kw_rt.stream)
		%b2d = kw_rt.reshape_view %b : (!kw_rt.buffer<tensor<2x16x2x32xf32>>) -> <tensor<32x64xf32>>
		%c = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<32x64xf32>>
		kw_rt.mul %b2d, %b2d, %c, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		%d = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<32x64xf32>>
		kw_rt.add %v2, %c, %d, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		kw_rt.silu %d, %out, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		%c0 = arith.constant 0 : i32
		kw_rt.dealloc %d, %st : (<tensor<32x64xf32>>, !kw_rt.stream)
		kw_rt.dealloc %c, %st : (<tensor<32x64xf32>>, !kw_rt.stream)
		kw_rt.dealloc %b, %st : (<tensor<2x16x2x32xf32>>, !kw_rt.stream)
		kw_rt.dealloc %a, %st : (<tensor<2x16x64xf32>>, !kw_rt.stream)
		return %c0 : i32
	}
}

// -----

// 场景 3：整条视图链全部死亡后，新缓冲允许正常复用 offset 0
module {
	// LINEAR-LABEL: func.func @reuse_after_chain_dies(
	// LINEAR-SAME: kw.workspace_bytes = 16384 : i64

	// REUSE-LABEL: func.func @reuse_after_chain_dies(
	// REUSE-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// REUSE-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// REUSE-SAME: kw.workspace_bytes = 8192 : i64
	// REUSE-NOT: kw_rt.alloc
	// REUSE-NOT: kw_rt.dealloc
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<2x16x64xf32>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<32x64xf32>>

	// LLVM-NOT: kw_rt.
	// LLVM-NOT: @kw_rt_alloc
	// LLVM-NOT: @kw_rt_free
	// LLVM-LABEL: llvm.func internal @reuse_after_chain_dies(
	func.func @reuse_after_chain_dies(%x: !kw_rt.buffer<tensor<2x16x64xf32>>, %out0: !kw_rt.buffer<tensor<32x64xf32>>, %out1: !kw_rt.buffer<tensor<32x64xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> i32 attributes {kw.num_inputs = 1 : i32, kw.num_outputs = 2 : i32, kw.workspace_bytes = 0 : i64} {
		%a = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<2x16x64xf32>>
		kw_rt.relu %x, %a, %st : (<tensor<2x16x64xf32>>, <tensor<2x16x64xf32>>, !kw_rt.stream)
		%v1 = kw_rt.reshape_view %a : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<2x16x2x32xf32>>
		%v2 = kw_rt.reshape_view %v1 : (!kw_rt.buffer<tensor<2x16x2x32xf32>>) -> <tensor<32x64xf32>>
		kw_rt.relu %v2, %out0, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		%b = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<32x64xf32>>
		kw_rt.silu %out0, %b, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		kw_rt.relu %b, %out1, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		%c0 = arith.constant 0 : i32
		kw_rt.dealloc %b, %st : (<tensor<32x64xf32>>, !kw_rt.stream)
		kw_rt.dealloc %a, %st : (<tensor<2x16x64xf32>>, !kw_rt.stream)
		return %c0 : i32
	}
}

// -----

// 场景 4：输入参数与权重表的 reshape_view 不分配 Workspace，仅内部 alloc 占用 8192B
module {
	// LINEAR-LABEL: func.func @external_arg_and_weight_views(
	// LINEAR-SAME: kw.workspace_bytes = 8192 : i64

	// REUSE-LABEL: func.func @external_arg_and_weight_views(
	// REUSE-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// REUSE-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// REUSE-SAME: kw.workspace_bytes = 8192 : i64
	// REUSE-NOT: kw_rt.alloc
	// REUSE-NOT: kw_rt.dealloc
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<32x64xf32>>

	// LLVM-NOT: kw_rt.
	// LLVM-NOT: @kw_rt_alloc
	// LLVM-NOT: @kw_rt_free
	// LLVM-LABEL: llvm.func internal @external_arg_and_weight_views(
	func.func @external_arg_and_weight_views(%x: !kw_rt.buffer<tensor<2x16x64xf32>>, %out: !kw_rt.buffer<tensor<32x64xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> i32 attributes {kw.num_inputs = 1 : i32, kw.num_outputs = 1 : i32, kw.workspace_bytes = 0 : i64} {
		%x2d = kw_rt.reshape_view %x : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<32x64xf32>>
		%w = kw_rt.get_weight %wt {name = "w0"} : (!kw_rt.weight_table) -> <tensor<2x16x64xf32>>
		%w2d = kw_rt.reshape_view %w : (!kw_rt.buffer<tensor<2x16x64xf32>>) -> <tensor<32x64xf32>>
		%tmp = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<32x64xf32>>
		kw_rt.add %x2d, %w2d, %tmp, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		kw_rt.relu %tmp, %out, %st : (<tensor<32x64xf32>>, <tensor<32x64xf32>>, !kw_rt.stream)
		%c0 = arith.constant 0 : i32
		kw_rt.dealloc %tmp, %st : (<tensor<32x64xf32>>, !kw_rt.stream)
		return %c0 : i32
	}
}
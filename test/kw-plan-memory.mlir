// RUN: %kw_opt %s --split-input-file --kw-plan-memory=mode=none | %filecheck %s --check-prefix=NONE
// RUN: %kw_opt %s --split-input-file --kw-plan-memory=mode=linear | %filecheck %s --check-prefix=LINEAR
// RUN: %kw_opt %s --split-input-file --kw-plan-memory=mode=reuse | %filecheck %s --check-prefix=REUSE

// 场景 1：真实 fp16_mlp_128 —— 静态推导 linear=352 KiB (360448), reuse=256 KiB (262144), 压缩率 27.27%
module {
	// NONE-LABEL: func.func @fp16_mlp_128(
	// NONE-SAME: kw.workspace_bytes = 0 : i64
	// NONE: kw_rt.alloc
	// NONE: kw_rt.dealloc

	// LINEAR-LABEL: func.func @fp16_mlp_128(
	// LINEAR-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// LINEAR-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// LINEAR-SAME: kw.workspace_bytes = 360448 : i64
	// LINEAR-NOT: kw_rt.alloc
	// LINEAR-NOT: kw_rt.dealloc
	// LINEAR: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf32>>
	// LINEAR: kw_rt.workspace_view %[[WS]] {offset = 131072 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf32>>
	// LINEAR: kw_rt.workspace_view %[[WS]] {offset = 262144 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf16>>
	// LINEAR: kw_rt.workspace_view %[[WS]] {offset = 327680 : i64} : (!kw_rt.workspace) -> <tensor<128x64xf32>>

	// REUSE-LABEL: func.func @fp16_mlp_128(
	// REUSE-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// REUSE-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// REUSE-SAME: kw.workspace_bytes = 262144 : i64
	// REUSE-NOT: kw_rt.alloc
	// REUSE-NOT: kw_rt.dealloc
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf32>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 131072 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf32>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf16>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 65536 : i64} : (!kw_rt.workspace) -> <tensor<128x64xf32>>
	func.func @fp16_mlp_128(%arg0: !kw_rt.buffer<tensor<128x128xf16>>, %arg1: !kw_rt.buffer<tensor<128x64xf32>>, %arg2: !kw_rt.weight_table, %arg3: !kw_rt.workspace, %arg4: !kw_rt.stream) -> i32 attributes {kw.num_inputs = 1 : i32, kw.num_outputs = 1 : i32, kw.workspace_bytes = 0 : i64} {
		%0 = kw_rt.get_weight %arg2 {name = "w_0_kn"} : (!kw_rt.weight_table) -> <tensor<128x256xf16>>
		%1 = kw_rt.alloc %arg4 : (!kw_rt.stream) -> <tensor<128x256xf32>>
		kw_rt.gemm %arg0, %0, %1, %arg4 {candidate = "wmma_64_aligned"} : (<tensor<128x128xf16>>, <tensor<128x256xf16>>, <tensor<128x256xf32>>, !kw_rt.stream)
		%2 = kw_rt.get_weight %arg2 {name = "b_0"} : (!kw_rt.weight_table) -> <tensor<256xf32>>
		%3 = kw_rt.alloc %arg4 : (!kw_rt.stream) -> <tensor<128x256xf32>>
		kw_rt.bias_relu %1, %2, %3, %arg4 : (<tensor<128x256xf32>>, <tensor<256xf32>>, <tensor<128x256xf32>>, !kw_rt.stream)
		%4 = kw_rt.alloc %arg4 : (!kw_rt.stream) -> <tensor<128x256xf16>>
		kw_rt.cast %3, %4, %arg4 : (<tensor<128x256xf32>>, <tensor<128x256xf16>>, !kw_rt.stream)
		%5 = kw_rt.get_weight %arg2 {name = "w_2_kn"} : (!kw_rt.weight_table) -> <tensor<256x64xf16>>
		%6 = kw_rt.alloc %arg4 : (!kw_rt.stream) -> <tensor<128x64xf32>>
		kw_rt.gemm %4, %5, %6, %arg4 {candidate = "wmma_64_aligned"} : (<tensor<128x256xf16>>, <tensor<256x64xf16>>, <tensor<128x64xf32>>, !kw_rt.stream)
		%7 = kw_rt.get_weight %arg2 {name = "b_2"} : (!kw_rt.weight_table) -> <tensor<64xf32>>
		kw_rt.bias_add %6, %7, %arg1, %arg4 : (<tensor<128x64xf32>>, <tensor<64xf32>>, <tensor<128x64xf32>>, !kw_rt.stream)
		%c0_i32 = arith.constant 0 : i32
		kw_rt.dealloc %6, %arg4 : (<tensor<128x64xf32>>, !kw_rt.stream)
		kw_rt.dealloc %4, %arg4 : (<tensor<128x256xf16>>, !kw_rt.stream)
		kw_rt.dealloc %3, %arg4 : (<tensor<128x256xf32>>, !kw_rt.stream)
		kw_rt.dealloc %1, %arg4 : (<tensor<128x256xf32>>, !kw_rt.stream)
		return %c0_i32 : i32
	}
}

// -----

// 场景 2：并行双分支（模拟 SwiGLU Gate/Up 重叠）—— %g/%u/%h 不得冲突，%y 可安全复用死亡的 %g
module {
	// LINEAR-LABEL: func.func @parallel_branches(
	// LINEAR-SAME: kw.workspace_bytes = 262144 : i64

	// REUSE-LABEL: func.func @parallel_branches(
	// REUSE-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// REUSE-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// REUSE-SAME: kw.workspace_bytes = 196608 : i64
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<128x128xf32>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 65536 : i64} : (!kw_rt.workspace) -> <tensor<128x128xf32>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 131072 : i64} : (!kw_rt.workspace) -> <tensor<128x128xf32>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<128x128xf32>>
	func.func @parallel_branches(%x: !kw_rt.buffer<tensor<128x128xf32>>, %out: !kw_rt.buffer<tensor<128x128xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> i32 attributes {kw.num_inputs = 1 : i32, kw.num_outputs = 1 : i32, kw.workspace_bytes = 0 : i64} {
		%wg = kw_rt.get_weight %wt {name = "wg"} : (!kw_rt.weight_table) -> <tensor<128x128xf32>>
		%g = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<128x128xf32>>
		kw_rt.gemm %x, %wg, %g, %st {candidate = "tiled"} : (<tensor<128x128xf32>>, <tensor<128x128xf32>>, <tensor<128x128xf32>>, !kw_rt.stream)
		%wu = kw_rt.get_weight %wt {name = "wu"} : (!kw_rt.weight_table) -> <tensor<128x128xf32>>
		%u = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<128x128xf32>>
		kw_rt.gemm %x, %wu, %u, %st {candidate = "tiled"} : (<tensor<128x128xf32>>, <tensor<128x128xf32>>, <tensor<128x128xf32>>, !kw_rt.stream)
		%h = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<128x128xf32>>
		kw_rt.relu %g, %h, %st : (<tensor<128x128xf32>>, <tensor<128x128xf32>>, !kw_rt.stream)
		%y = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<128x128xf32>>
		kw_rt.gemm %u, %h, %y, %st {candidate = "tiled"} : (<tensor<128x128xf32>>, <tensor<128x128xf32>>, <tensor<128x128xf32>>, !kw_rt.stream)
		kw_rt.relu %y, %out, %st : (<tensor<128x128xf32>>, <tensor<128x128xf32>>, !kw_rt.stream)
		%c0 = arith.constant 0 : i32
		kw_rt.dealloc %y, %st : (<tensor<128x128xf32>>, !kw_rt.stream)
		kw_rt.dealloc %h, %st : (<tensor<128x128xf32>>, !kw_rt.stream)
		kw_rt.dealloc %u, %st : (<tensor<128x128xf32>>, !kw_rt.stream)
		kw_rt.dealloc %g, %st : (<tensor<128x128xf32>>, !kw_rt.stream)
		return %c0 : i32
	}
}

// -----

// 场景 3：相邻空闲块合并 + 贴紧高水位线延伸 —— %a/%b 合并为 [0, 128 KiB)，%c (192 KiB) 从 0 延伸
module {
	// LINEAR-LABEL: func.func @coalesce_and_extend(
	// LINEAR-SAME: kw.workspace_bytes = 327680 : i64

	// REUSE-LABEL: func.func @coalesce_and_extend(
	// REUSE-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
	// REUSE-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
	// REUSE-SAME: kw.workspace_bytes = 196608 : i64
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<128x128xf32>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 65536 : i64} : (!kw_rt.workspace) -> <tensor<128x128xf32>>
	// REUSE: kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<384x128xf32>>
	func.func @coalesce_and_extend(%x0: !kw_rt.buffer<tensor<128x128xf32>>, %x1: !kw_rt.buffer<tensor<384x128xf32>>, %out0: !kw_rt.buffer<tensor<128x128xf32>>, %out1: !kw_rt.buffer<tensor<384x128xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> i32 attributes {kw.num_inputs = 2 : i32, kw.num_outputs = 2 : i32, kw.workspace_bytes = 0 : i64} {
		%a = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<128x128xf32>>
		kw_rt.relu %x0, %a, %st : (<tensor<128x128xf32>>, <tensor<128x128xf32>>, !kw_rt.stream)
		%b = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<128x128xf32>>
		kw_rt.relu %x0, %b, %st : (<tensor<128x128xf32>>, <tensor<128x128xf32>>, !kw_rt.stream)
		kw_rt.gemm %a, %b, %out0, %st {candidate = "tiled"} : (<tensor<128x128xf32>>, <tensor<128x128xf32>>, <tensor<128x128xf32>>, !kw_rt.stream)
		%c = kw_rt.alloc %st : (!kw_rt.stream) -> <tensor<384x128xf32>>
		kw_rt.relu %x1, %c, %st : (<tensor<384x128xf32>>, <tensor<384x128xf32>>, !kw_rt.stream)
		kw_rt.relu %c, %out1, %st : (<tensor<384x128xf32>>, <tensor<384x128xf32>>, !kw_rt.stream)
		%c0 = arith.constant 0 : i32
		kw_rt.dealloc %c, %st : (<tensor<384x128xf32>>, !kw_rt.stream)
		kw_rt.dealloc %b, %st : (<tensor<128x128xf32>>, !kw_rt.stream)
		kw_rt.dealloc %a, %st : (<tensor<128x128xf32>>, !kw_rt.stream)
		return %c0 : i32
	}
}

// -----

// 场景 4：零中间缓冲单层 GEMM（对应 fp16_linear_nobias）—— linear/reuse 均保持 workspace_bytes = 0
module {
	// LINEAR-LABEL: func.func @zero_alloc_linear(
	// LINEAR-SAME: kw.workspace_bytes = 0 : i64
	// LINEAR-NOT: kw_rt.alloc
	// LINEAR-NOT: kw_rt.dealloc
	// LINEAR-NOT: kw_rt.workspace_view

	// REUSE-LABEL: func.func @zero_alloc_linear(
	// REUSE-SAME: kw.workspace_bytes = 0 : i64
	// REUSE-NOT: kw_rt.alloc
	// REUSE-NOT: kw_rt.dealloc
	// REUSE-NOT: kw_rt.workspace_view
	func.func @zero_alloc_linear(%x: !kw_rt.buffer<tensor<128x128xf16>>, %out: !kw_rt.buffer<tensor<128x64xf32>>, %wt: !kw_rt.weight_table, %ws: !kw_rt.workspace, %st: !kw_rt.stream) -> i32 attributes {kw.num_inputs = 1 : i32, kw.num_outputs = 1 : i32, kw.workspace_bytes = 0 : i64} {
		%w = kw_rt.get_weight %wt {name = "w0"} : (!kw_rt.weight_table) -> <tensor<128x64xf16>>
		kw_rt.gemm %x, %w, %out, %st {candidate = "wmma_64_aligned"} : (<tensor<128x128xf16>>, <tensor<128x64xf16>>, <tensor<128x64xf32>>, !kw_rt.stream)
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}
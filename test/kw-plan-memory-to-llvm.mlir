// RUN: %kw_opt %s --kw-plan-memory=mode=reuse --kw-lower-to-llvm | %filecheck %s --check-prefix=MLIR
// RUN: %kw_opt %s --kw-plan-memory=mode=reuse --kw-lower-to-llvm | %mlir_translate --mlir-to-llvmir | %filecheck %s --check-prefix=LLVMIR

// MLIR-NOT: kw_rt.
// MLIR-NOT: @kw_rt_alloc
// MLIR-NOT: @kw_rt_free
// MLIR-LABEL: llvm.func internal @forward(
// MLIR: %[[OFF1:[a-zA-Z0-9_]+]] = llvm.mlir.constant(131072 : i64) : i64
// MLIR: llvm.getelementptr %{{[a-zA-Z0-9_]+}}[%[[OFF1]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// MLIR: %[[OFF2:[a-zA-Z0-9_]+]] = llvm.mlir.constant(65536 : i64) : i64
// MLIR: llvm.getelementptr %{{[a-zA-Z0-9_]+}}[%[[OFF2]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// MLIR-LABEL: llvm.func @kw_model_forward(
// MLIR-SAME: %{{.*}}: !llvm.ptr, %{{.*}}: i32, %{{.*}}: !llvm.ptr, %{{.*}}: i32, %{{.*}}: !llvm.ptr, %{{.*}}: !llvm.ptr, %{{.*}}: i64, %{{.*}}: !llvm.ptr) -> i32
// MLIR: llvm.ptrtoint
// MLIR: llvm.icmp "eq"
// MLIR: llvm.icmp "slt"
// MLIR: llvm.and
// MLIR: llvm.icmp "ne"
// MLIR: llvm.cond_br
// MLIR: llvm.call @forward

// LLVMIR-NOT: @kw_rt_alloc
// LLVMIR-NOT: @kw_rt_free
// LLVMIR-LABEL: define internal i32 @forward(
// LLVMIR: getelementptr i8, ptr %{{.*}}, i64 131072
// LLVMIR: getelementptr i8, ptr %{{.*}}, i64 65536
// LLVMIR-LABEL: define i32 @kw_model_forward(
// LLVMIR-SAME: ptr %{{.*}}, i32 %{{.*}}, ptr %{{.*}}, i32 %{{.*}}, ptr %{{.*}}, ptr %{{.*}}, i64 %{{.*}}, ptr %{{.*}})
// LLVMIR: call i32 @forward(

module {
	func.func @forward(%arg0: !kw_rt.buffer<tensor<128x128xf16>>, %arg1: !kw_rt.buffer<tensor<128x64xf32>>, %arg2: !kw_rt.weight_table, %arg3: !kw_rt.workspace, %arg4: !kw_rt.stream) -> i32 attributes {kw.num_inputs = 1 : i32, kw.num_outputs = 1 : i32, kw.workspace_bytes = 0 : i64} {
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
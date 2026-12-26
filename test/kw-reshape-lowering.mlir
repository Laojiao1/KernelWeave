// RUN: %kw_opt %s --kw-verify-graph --kw-dispatch-gemm --kw-lower-to-rt | %filecheck %s --check-prefix=RT
// RUN: %kw_opt %s --kw-verify-graph --kw-dispatch-gemm --kw-lower-to-rt --kw-lower-to-llvm | %filecheck %s --check-prefix=MLIR
// RUN: %kw_opt %s --kw-verify-graph --kw-dispatch-gemm --kw-lower-to-rt --kw-lower-to-llvm | %mlir_translate --mlir-to-llvmir | %filecheck %s --check-prefix=LLVMIR

// RT-NOT: kw.reshape
// RT-LABEL: func.func @forward(
// RT-SAME: %[[X:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<2x17x64xf16>>,
// RT-SAME: %[[OUT:[a-zA-Z0-9_]+]]: !kw_rt.buffer<tensor<2x17x128xf16>>,
// RT-SAME: %[[WT:[a-zA-Z0-9_]+]]: !kw_rt.weight_table,
// RT-SAME: %[[WS:[a-zA-Z0-9_]+]]: !kw_rt.workspace,
// RT-SAME: %[[ST:[a-zA-Z0-9_]+]]: !kw_rt.stream) -> i32
// RT: %[[X2D:.*]] = kw_rt.reshape_view %[[X]] : (<tensor<2x17x64xf16>>) -> <tensor<34x64xf16>>
// RT: %[[W:.*]] = kw_rt.get_weight %[[WT]] {name = "w0"}
// RT: %[[MM:.*]] = kw_rt.alloc %[[ST]] : (!kw_rt.stream) -> <tensor<34x128xf32>>
// RT: kw_rt.gemm %[[X2D]], %[[W]], %[[MM]], %[[ST]] {candidate = "tiled", transpose_b = true}
// RT: %[[C16:.*]] = kw_rt.alloc %[[ST]] : (!kw_rt.stream) -> <tensor<34x128xf16>>
// RT: kw_rt.cast %[[MM]], %[[C16]], %[[ST]]
// RT: %[[Y3D:.*]] = kw_rt.reshape_view %[[C16]] : (<tensor<34x128xf16>>) -> <tensor<2x17x128xf16>>
// RT: kw_rt.cast %[[Y3D]], %[[OUT]], %[[ST]]
// RT: kw_rt.dealloc %[[C16]], %[[ST]]
// RT: kw_rt.dealloc %[[MM]], %[[ST]]
// RT: return

// MLIR-NOT: kw_rt.reshape_view
// MLIR-LABEL: llvm.func internal @forward(
// MLIR-SAME: %[[IN:[a-zA-Z0-9_]+]]: !llvm.ptr,
// MLIR: llvm.store %[[IN]],
// MLIR-DAG: llvm.mlir.constant(34 : i64) : i64
// MLIR-DAG: llvm.mlir.constant(64 : i64) : i64
// MLIR: llvm.call @kw_rt_gemm(
// MLIR: llvm.call @kw_rt_cast(

// LLVMIR-LABEL: define internal i32 @forward(
// LLVMIR: call i32 @kw_rt_gemm(
// LLVMIR: call i32 @kw_rt_cast(

module {
	kw.weight @w0 : tensor<128x64xf16> {layout = "NK", source = "w0", transform = "none"}

	func.func @forward(%x: tensor<2x17x64xf16>) -> tensor<2x17x128xf16> {
		%x2d = kw.reshape %x : tensor<2x17x64xf16> -> tensor<34x64xf16>
		%w0 = kw.get_weight @w0 : tensor<128x64xf16>
		%mm = kw.matmul %x2d, %w0 {transpose_b = true} : (tensor<34x64xf16>, tensor<128x64xf16>) -> tensor<34x128xf32>
		%c16 = kw.cast %mm : tensor<34x128xf32> -> tensor<34x128xf16>
		%y3d = kw.reshape %c16 : tensor<34x128xf16> -> tensor<2x17x128xf16>
		return %y3d : tensor<2x17x128xf16>
	}
}
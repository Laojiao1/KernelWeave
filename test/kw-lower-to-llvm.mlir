// RUN: %kw_opt %s --kw-verify-graph --kw-dispatch-gemm --kw-lower-to-rt --kw-lower-to-llvm | %filecheck %s --check-prefix=MLIR
// RUN: %kw_opt %s --kw-verify-graph --kw-dispatch-gemm --kw-lower-to-rt --kw-lower-to-llvm | %mlir_translate --mlir-to-llvmir | %filecheck %s --check-prefix=LLVMIR

// MLIR-NOT: kw_rt.
// MLIR-DAG: llvm.mlir.global internal constant @__kw_str_w1("w1\00")
// MLIR-DAG: llvm.mlir.global internal constant @__kw_str_b1("b1\00")
// MLIR-DAG: llvm.func @kw_rt_lookup_weight(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
// MLIR-DAG: llvm.func @kw_rt_alloc(i64, !llvm.ptr, !llvm.ptr) -> i32
// MLIR-DAG: llvm.func @kw_rt_gemm(!llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr) -> i32
// MLIR-DAG: llvm.func @kw_rt_bias_add(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
// MLIR-DAG: llvm.func @kw_rt_free(!llvm.ptr, !llvm.ptr) -> i32
// MLIR-LABEL: llvm.func internal @forward(
// MLIR: llvm.call @kw_rt_lookup_weight
// MLIR: llvm.call @kw_rt_alloc
// MLIR: llvm.call @kw_rt_gemm
// MLIR: llvm.call @kw_rt_bias_add
// MLIR: llvm.call @kw_rt_free
// MLIR-LABEL: llvm.func @kw_model_forward(
// MLIR: llvm.icmp "ne"
// MLIR: llvm.cond_br
// MLIR: llvm.call @forward

// LLVMIR-DAG: @__kw_str_w1 = internal constant [3 x i8] c"w1\00"
// LLVMIR-DAG: declare i32 @kw_rt_gemm(ptr, ptr, ptr, i32, i32, ptr)
// LLVMIR-LABEL: define internal i32 @forward(
// LLVMIR: alloca { ptr, i32, i32, [4 x i64], [4 x i64] }, i64 1, align 8
// LLVMIR: call i32 @kw_rt_gemm(
// LLVMIR-LABEL: define i32 @kw_model_forward(
// LLVMIR: call i32 @forward(

module {
	kw.weight @w1 : tensor<256x128xf32> {layout = "NK", source = "w1", transform = "none"}
	kw.weight @b1 : tensor<256xf32> {layout = "1D", source = "b1", transform = "none"}

	func.func @forward(%x: tensor<128x128xf32>) -> tensor<128x256xf32> {
		%w1 = kw.get_weight @w1 : tensor<256x128xf32>
		%b1 = kw.get_weight @b1 : tensor<256xf32>
		%h1 = kw.matmul %x, %w1 {transpose_b = true} : (tensor<128x128xf32>, tensor<256x128xf32>) -> tensor<128x256xf32>
		%h2 = kw.bias_add %h1, %b1 : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
		return %h2 : tensor<128x256xf32>
	}
}
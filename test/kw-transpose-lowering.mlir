// RUN: %kw_opt %s --kw-lower-to-rt --kw-plan-memory=mode=reuse | %filecheck %s --check-prefix=RT
// RUN: %kw_opt %s --kw-lower-to-rt --kw-plan-memory=mode=reuse --kw-lower-to-llvm | %filecheck %s --check-prefix=MLIR
// RUN: %kw_opt %s --kw-lower-to-rt --kw-plan-memory=mode=reuse --kw-lower-to-llvm | %mlir_translate --mlir-to-llvmir | %filecheck %s --check-prefix=LLVMIR

// 验证 reshape_view + 终结 transpose 直写 %out_0：零动态分配、workspace_bytes = 0、栈上打包 [4 x i32] perm。
// RT-LABEL: func.func @mha_q_transpose(
// RT-SAME: kw.workspace_bytes = 0 : i64
// RT-NOT: kw_rt.alloc
// RT-NOT: kw_rt.dealloc
// RT: %[[V:.*]] = kw_rt.reshape_view %arg0 : (<tensor<2x17x512xf16>>) -> <tensor<2x17x8x64xf16>>
// RT: kw_rt.transpose %[[V]], %arg1, %arg4 {perm = array<i64: 0, 2, 1, 3>} : (<tensor<2x17x8x64xf16>>, <tensor<2x8x17x64xf16>>, !kw_rt.stream)

// MLIR-NOT: kw_rt.
// MLIR-LABEL: llvm.func internal @mha_q_transpose(
// MLIR: llvm.alloca %{{.*}} x !llvm.array<4 x i32>
// MLIR: llvm.call @kw_rt_transpose(

// LLVMIR-LABEL: define internal i32 @mha_q_transpose(
// LLVMIR: alloca [4 x i32]
// LLVMIR: call i32 @kw_rt_transpose(
module {
	func.func @mha_q_transpose(%x: tensor<2x17x512xf16>) -> tensor<2x8x17x64xf16> {
		%q4 = kw.reshape %x : tensor<2x17x512xf16> -> tensor<2x17x8x64xf16>
		%qt = kw.transpose %q4 {perm = array<i64: 0, 2, 1, 3>}
			: tensor<2x17x8x64xf16> -> tensor<2x8x17x64xf16>
		return %qt : tensor<2x8x17x64xf16>
	}
}
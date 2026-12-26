// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-fuse-silu-mul | %filecheck %s --check-prefix=FUSE
// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-fuse-silu-mul --kw-lower-to-rt --kw-plan-memory=mode=reuse | %filecheck %s --check-prefix=RT
// RUN: %kw_opt %s --split-input-file --kw-verify-graph --kw-fuse-silu-mul --kw-lower-to-rt --kw-plan-memory=mode=reuse --kw-lower-to-llvm | %mlir_translate --mlir-to-llvmir --split-input-file | %filecheck %s --check-prefix=LLVMIR

// 场景 1：3D FP16 silu + mul（正序）+ add 残差 -> 融合 silu_mul，Workspace 仅 4352 B（2*17*64*2）
module {
	// FUSE-LABEL: func.func @forward(
	// FUSE-NOT: kw.silu %
	// FUSE-NOT: kw.mul
	// FUSE: %[[SM:.*]] = kw.silu_mul %arg0, %arg1 : (tensor<2x17x64xf16>, tensor<2x17x64xf16>) -> tensor<2x17x64xf16>
	// FUSE: %[[ADD:.*]] = kw.add %[[SM]], %arg0 : (tensor<2x17x64xf16>, tensor<2x17x64xf16>) -> tensor<2x17x64xf16>
	// FUSE: return %[[ADD]]

	// RT-LABEL: func.func @forward(
	// RT-SAME: kw.workspace_bytes = 4352 : i64
	// RT-NOT: kw_rt.alloc
	// RT: kw_rt.silu_mul %arg0, %arg1, %{{.*}}, %{{.*}} : (<tensor<2x17x64xf16>>, <tensor<2x17x64xf16>>, <tensor<2x17x64xf16>>, !kw_rt.stream)
	// RT: kw_rt.add %{{.*}}, %arg0, %arg2, %{{.*}}

	// LLVMIR-LABEL: define internal i32 @forward(
	// LLVMIR: call i32 @kw_rt_silu_mul(
	// LLVMIR: call i32 @kw_rt_add(
	func.func @forward(%g: tensor<2x17x64xf16>, %u: tensor<2x17x64xf16>) -> tensor<2x17x64xf16> {
		%s = kw.silu %g : tensor<2x17x64xf16> -> tensor<2x17x64xf16>
		%m = kw.mul %s, %u : (tensor<2x17x64xf16>, tensor<2x17x64xf16>) -> tensor<2x17x64xf16>
		%a = kw.add %m, %g : (tensor<2x17x64xf16>, tensor<2x17x64xf16>) -> tensor<2x17x64xf16>
		return %a : tensor<2x17x64xf16>
	}
}

// -----

// 场景 2：反序 mul(up, silu(gate)) -> silu_mul(gate, up) 参数顺序正确归位
module {
	// FUSE-LABEL: func.func @fuse_fp16_rhs(
	// FUSE-NOT: kw.silu %
	// FUSE-NOT: kw.mul
	// FUSE: kw.silu_mul %arg0, %arg1 : (tensor<2x17x64xf16>, tensor<2x17x64xf16>) -> tensor<2x17x64xf16>

	// RT-LABEL: func.func @fuse_fp16_rhs(
	// RT-SAME: kw.workspace_bytes = 0 : i64
	// RT: kw_rt.silu_mul

	// LLVMIR-LABEL: define internal i32 @fuse_fp16_rhs(
	// LLVMIR: call i32 @kw_rt_silu_mul(
	func.func @fuse_fp16_rhs(%g: tensor<2x17x64xf16>, %u: tensor<2x17x64xf16>) -> tensor<2x17x64xf16> {
		%s = kw.silu %g : tensor<2x17x64xf16> -> tensor<2x17x64xf16>
		%m = kw.mul %u, %s : (tensor<2x17x64xf16>, tensor<2x17x64xf16>) -> tensor<2x17x64xf16>
		return %m : tensor<2x17x64xf16>
	}
}

// -----

// 场景 3：多消费者保护 —— %s 同时被 mul 和 return 使用时绝不融合
module {
	// FUSE-LABEL: func.func @multi_use_fp16_no_fuse(
	// FUSE: kw.silu
	// FUSE: kw.mul
	// FUSE-NOT: kw.silu_mul

	// RT-LABEL: func.func @multi_use_fp16_no_fuse(
	// RT: kw_rt.silu
	// RT: kw_rt.mul

	// LLVMIR-LABEL: define internal i32 @multi_use_fp16_no_fuse(
	// LLVMIR: call i32 @kw_rt_silu(
	// LLVMIR: call i32 @kw_rt_mul(
	func.func @multi_use_fp16_no_fuse(%g: tensor<2x17x64xf16>, %u: tensor<2x17x64xf16>) -> (tensor<2x17x64xf16>, tensor<2x17x64xf16>) {
		%s = kw.silu %g : tensor<2x17x64xf16> -> tensor<2x17x64xf16>
		%m = kw.mul %s, %u : (tensor<2x17x64xf16>, tensor<2x17x64xf16>) -> tensor<2x17x64xf16>
		return %s, %m : tensor<2x17x64xf16>, tensor<2x17x64xf16>
	}
}
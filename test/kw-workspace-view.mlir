// RUN: %kw_opt %s | %filecheck %s

// CHECK-LABEL: func.func @workspace_view_valid(
// CHECK-SAME: %[[WS:.*]]: !kw_rt.workspace,
// CHECK-SAME: %[[ST:.*]]: !kw_rt.stream) -> i32
// CHECK: %[[B0:.*]] = kw_rt.workspace_view %[[WS]] {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf32>>
// CHECK: %[[B1:.*]] = kw_rt.workspace_view %[[WS]] {offset = 131072 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf16>>
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: return %[[ZERO]] : i32
module {
	func.func @workspace_view_valid(%ws: !kw_rt.workspace, %stream: !kw_rt.stream) -> i32 {
		%b0 = kw_rt.workspace_view %ws {offset = 0 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf32>>
		%b1 = kw_rt.workspace_view %ws {offset = 131072 : i64} : (!kw_rt.workspace) -> <tensor<128x256xf16>>
		%c0 = arith.constant 0 : i32
		return %c0 : i32
	}
}
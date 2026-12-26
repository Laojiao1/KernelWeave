#include "KernelWeave/Common/ABI.h"
#include "KernelWeave/Dialect/KWRT/KWRTDialect.h"
#include "KernelWeave/Dialect/KWRT/KWRTOps.h"
#include "KernelWeave/Dialect/KWRT/KWRTTypes.h"
#include "KernelWeave/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringSwitch.h"
#include <cassert>

namespace mlir::kw {
namespace {

// 第 2 次跨类型转换器：所有设备缓冲与句柄类型在 LLVM 层面统一降为不透明指针 !llvm.ptr
struct KWRTToLLVMTypeConverter : public TypeConverter {
	KWRTToLLVMTypeConverter(MLIRContext *ctx) {
		addConversion([](Type type) { return type; });
		auto ptrTy = LLVM::LLVMPointerType::get(ctx);
		addConversion([ptrTy](kw_rt::BufferType) -> Type { return ptrTy; });
		addConversion([ptrTy](kw_rt::WeightTableType) -> Type { return ptrTy; });
		addConversion([ptrTy](kw_rt::WorkspaceType) -> Type { return ptrTy; });
		addConversion([ptrTy](kw_rt::StreamType) -> Type { return ptrTy; });
	}
};

// 构造与 include/KernelWeave/Common/ABI.h 中 KwTensorDesc 逐字节一致的 80B LLVM 结构体类型：
//   { ptr data (0..7), i32 rank (8..11), i32 dtype (12..15),
//     [4 x i64] sizes (16..47), [4 x i64] strides (48..79) }
static LLVM::LLVMStructType getTensorDescStructType(MLIRContext *ctx) {
	auto ptrTy = LLVM::LLVMPointerType::get(ctx);
	auto i32Ty = IntegerType::get(ctx, 32);
	auto i64Ty = IntegerType::get(ctx, 64);
	auto arr4I64Ty = LLVM::LLVMArrayType::get(i64Ty, 4);
	return LLVM::LLVMStructType::getLiteral(ctx, {ptrTy, i32Ty, i32Ty, arr4I64Ty, arr4I64Ty});
}

// 查找或声明外部 C 运行库函数（位于 module 顶层，避免重复声明）
static LLVM::LLVMFuncOp getOrDeclareExternFunc(ModuleOp module, OpBuilder &builder,
	Location loc, StringRef name, Type retTy, ArrayRef<Type> argTypes) {
	if (auto existing = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
		return existing;
	OpBuilder::InsertionGuard guard(builder);
	builder.setInsertionPointToStart(module.getBody()); // RAII 守卫：函数执行完毕后，guard 析构，还原 builder 的位置
	auto fnTy = LLVM::LLVMFunctionType::get(retTy, argTypes);
	return builder.create<LLVM::LLVMFuncOp>(loc, name, fnTy, LLVM::Linkage::External);
}

// 为权重名称创建带 '\0' 结尾的只读全局 C 字符串（同名权重自动复用，不重复定义）
static Value getOrCreateCStringPtr(ModuleOp module, OpBuilder &builder, Location loc, StringRef text) {
	std::string symName = ("__kw_str_" + text).str();
	LLVM::GlobalOp global = module.lookupSymbol<LLVM::GlobalOp>(symName);
	if (!global) {
		OpBuilder::InsertionGuard guard(builder);
		builder.setInsertionPointToStart(module.getBody());
		std::string nulTerminated = text.str();
		nulTerminated.push_back('\0');
		auto i8Ty = IntegerType::get(builder.getContext(), 8);
		auto arrTy = LLVM::LLVMArrayType::get(i8Ty, nulTerminated.size());
		global = builder.create<LLVM::GlobalOp>(
			loc, arrTy, /*isConstant=*/true, LLVM::Linkage::Internal,
			symName, builder.getStringAttr(nulTerminated));
	}
	return builder.create<LLVM::AddressOfOp>(loc, global);
}

// 在主机栈上分配一个 80 字节的 KwTensorDesc，填充裸指针、rank、dtype、sizes 和 strides
static Value emitTensorDescOnStack(OpBuilder &builder, Location loc, Value devPtr, RankedTensorType tensorTy) {
	MLIRContext *ctx = builder.getContext();
	auto ptrTy = LLVM::LLVMPointerType::get(ctx);
	auto i32Ty = IntegerType::get(ctx, 32);
	auto i64Ty = IntegerType::get(ctx, 64);
	LLVM::LLVMStructType descTy = getTensorDescStructType(ctx);

	// 值为 1 的 i64 常量
	Value c1 = builder.create<LLVM::ConstantOp>(loc, i64Ty, static_cast<int64_t>(1));
	// 在当前函数的栈帧上分配一个 descTy 结构体，8 字节对齐，返回指向这块占内存的指针 descPtr
	Value descPtr = builder.create<LLVM::AllocaOp>(loc, ptrTy, descTy, c1, /*alignment=*/8);

	// ----- 写入前三个标量字段：GEPOp 算地址 + StoreOp 写值：
	// 字段 0: void* data，偏移 0..7
	Value fData = builder.create<LLVM::GEPOp>(loc, ptrTy, descTy, descPtr, ArrayRef<LLVM::GEPArg>{0, 0});
	builder.create<LLVM::StoreOp>(loc, devPtr, fData);

	// 字段 1: int32_t rank，偏移 8..11
	const int64_t rank = tensorTy.getRank(); // getRank() 拿到张量维度
	assert(rank >= 1 && rank <= 4 && "KwTensorDesc only supports rank 1..4");
	Value fRank = builder.create<LLVM::GEPOp>(loc, ptrTy, descTy, descPtr, ArrayRef<LLVM::GEPArg>{0, 1});
	Value vRank = builder.create<LLVM::ConstantOp>(loc, i32Ty, rank);
	builder.create<LLVM::StoreOp>(loc, vRank, fRank);

	// 字段 2: int32_t dtype（与 ABI.h 中 KwDType 枚举对齐），偏移 12..15
	const int64_t dtypeCode = tensorTy.getElementType().isF16() ? KW_F16 : KW_F32;
	Value fDtype = builder.create<LLVM::GEPOp>(loc, ptrTy, descTy, descPtr, ArrayRef<LLVM::GEPArg>{0, 2});
	Value vDtype = builder.create<LLVM::ConstantOp>(loc, i32Ty, dtypeCode);
	builder.create<LLVM::StoreOp>(loc, vDtype, fDtype);

	// 在编译期，计算连续行主序步长（strides[rank-1] = 1，向前累乘）
	int64_t sizes[4] = {0, 0, 0, 0};
	int64_t strides[4] = {0, 0, 0, 0};
	int64_t runningStride = 1;
	// 从最后一维往前算步长（行主序）
	for (int64_t i = rank - 1; i >= 0; --i) {
		sizes[i] = tensorTy.getDimSize(i);
		strides[i] = runningStride;
		runningStride *= sizes[i];
	}

	// 字段 3: sizes[0..3], field 4: strides[0..3]
	for (int32_t i = 0; i < 4; ++i) {
		Value fSize = builder.create<LLVM::GEPOp>(loc, ptrTy, descTy, descPtr, ArrayRef<LLVM::GEPArg>{0, 3, i});
		Value vSize = builder.create<LLVM::ConstantOp>(loc, i64Ty, sizes[i]);
		builder.create<LLVM::StoreOp>(loc, vSize, fSize);

		Value fStride = builder.create<LLVM::GEPOp>(loc, ptrTy, descTy, descPtr, ArrayRef<LLVM::GEPArg>{0, 4, i});
		Value vStride = builder.create<LLVM::ConstantOp>(loc, i64Ty, strides[i]);
		builder.create<LLVM::StoreOp>(loc, vStride, fStride);
	}
	return descPtr;
}

// 计算张量总字节数（用于 kw_rt_alloc）。
static int64_t computeTensorBytes(RankedTensorType tensorTy) {
	int64_t elemBytes = tensorTy.getElementType().isF16() ? 2 : 4;
	return tensorTy.getNumElements() * elemBytes;
}

// 把字符串形式的 candidate 属性编码为 ABI.h 中 KwGemmCandidate 整数枚举。
static int32_t encodeGemmCandidate(StringRef cand) {
	return llvm::StringSwitch<int32_t>(cand)
		.Case("tiled", KW_GEMM_TILED)
		.Case("wmma_64_aligned", KW_GEMM_WMMA_64_ALIGNED)
		.Case("wmma_64_general", KW_GEMM_WMMA_64_GENERAL)
		.Case("wmma_128_aligned", KW_GEMM_WMMA_128_ALIGNED)
		.Case("wmma_128_general", KW_GEMM_WMMA_128_GENERAL)
		.Default(KW_GEMM_AUTO);
}

// 把每次运行时 C 调用返回的 i32 状态码累或进函数入口的 %status_slot，避免静默吞掉错误
static void accumulateStatus(OpBuilder &builder, Location loc, const llvm::DenseMap<Operation *, Value> &statusSlots,
	Operation *op, Value callErr) {
	auto parentFunc = op->getParentOfType<LLVM::LLVMFuncOp>();
	auto it = statusSlots.find(parentFunc.getOperation());
	if (it == statusSlots.end())
		return;
	Value slot = it->second;
	auto i32Ty = IntegerType::get(builder.getContext(), 32);
	Value prev = builder.create<LLVM::LoadOp>(loc, i32Ty, slot);
	Value next = builder.create<LLVM::OrOp>(loc, prev, callErr);
	builder.create<LLVM::StoreOp>(loc, next, slot);
}

// 通用辅助：为一元 DPS 算子打包 2 个 KwTensorDesc 并调用对应 kw_rt_* C 接口。
static void emitUnaryTensorCall(Operation *op, Value inPtr, RankedTensorType inTy,
	Value dstPtr, RankedTensorType dstTy, Value streamPtr, StringRef calleeName,
	const llvm::DenseMap<Operation *, Value> &statusSlots,
	ConversionPatternRewriter &rewriter) {
	Location loc = op->getLoc();
	ModuleOp module = op->getParentOfType<ModuleOp>();
	auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
	auto i32Ty = rewriter.getI32Type();

	Value descIn = emitTensorDescOnStack(rewriter, loc, inPtr, inTy);
	Value descDst = emitTensorDescOnStack(rewriter, loc, dstPtr, dstTy);

	LLVM::LLVMFuncOp callee = getOrDeclareExternFunc(
		module, rewriter, loc, calleeName, i32Ty, {ptrTy, ptrTy, ptrTy});
	auto call = rewriter.create<LLVM::CallOp>(
		loc, callee, ValueRange{descIn, descDst, streamPtr});
	accumulateStatus(rewriter, loc, statusSlots, op, call.getResult());
}

// 通用辅助：为二元 DPS 算子打包 3 个 KwTensorDesc 并调用对应 kw_rt_* C 接口。
static void emitBinaryTensorCall(Operation *op, Value lhsPtr, RankedTensorType lhsTy,
	Value rhsPtr, RankedTensorType rhsTy, Value dstPtr, RankedTensorType dstTy,
	Value streamPtr, StringRef calleeName,
	const llvm::DenseMap<Operation *, Value> &statusSlots,
	ConversionPatternRewriter &rewriter) {
	Location loc = op->getLoc();
	ModuleOp module = op->getParentOfType<ModuleOp>();
	auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext());
	auto i32Ty = rewriter.getI32Type();

	Value descLhs = emitTensorDescOnStack(rewriter, loc, lhsPtr, lhsTy);
	Value descRhs = emitTensorDescOnStack(rewriter, loc, rhsPtr, rhsTy);
	Value descDst = emitTensorDescOnStack(rewriter, loc, dstPtr, dstTy);

	LLVM::LLVMFuncOp callee = getOrDeclareExternFunc(
		module, rewriter, loc, calleeName, i32Ty, {ptrTy, ptrTy, ptrTy, ptrTy});
	auto call = rewriter.create<LLVM::CallOp>(
		loc, callee, ValueRange{descLhs, descRhs, descDst, streamPtr});
	accumulateStatus(rewriter, loc, statusSlots, op, call.getResult());
}

// 将 func.func 转为内部 llvm.func，并在入口块顶部插入 %status_slot = alloca i32 初始为 0
struct FuncToLLVMLowering : public OpConversionPattern<func::FuncOp> {
	FuncToLLVMLowering(TypeConverter &tc, MLIRContext *ctx, llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(func::FuncOp funcOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		FunctionType oldTy = funcOp.getFunctionType(); // 拿到旧参数每个输入参数的类型
		TypeConverter::SignatureConversion sigConv(oldTy.getNumInputs());
		SmallVector<Type> llvmArgTypes;
		for (auto [idx, argTy] : llvm::enumerate(oldTy.getInputs())) {
			Type converted = getTypeConverter()->convertType(argTy); // 转换为 !llvm.ptr
			sigConv.addInputs(idx, converted);
			llvmArgTypes.push_back(converted);
		}
		Type retTy = getTypeConverter()->convertType(oldTy.getResult(0));
		auto llvmFnTy = LLVM::LLVMFunctionType::get(retTy, llvmArgTypes);

		// 内部函数设为 Internal 链接属性，仅由后面生成的 @kw_model_forward 对外暴露
		auto newFunc = rewriter.create<LLVM::LLVMFuncOp>(
			funcOp.getLoc(), funcOp.getName(), llvmFnTy, LLVM::Linkage::Internal);

		// 透传 kw.num_inputs / kw.num_outputs 属性，供后处理生成 @kw_model_forward 使用
		if (auto nIn = funcOp->getAttr("kw.num_inputs"))
			newFunc->setAttr("kw.num_inputs", nIn);
		if (auto nOut = funcOp->getAttr("kw.num_outputs"))
			newFunc->setAttr("kw.num_outputs", nOut);
		if (auto wsBytes = funcOp->getAttr("kw.workspace_bytes"))
			newFunc->setAttr("kw.workspace_bytes", wsBytes);

		rewriter.inlineRegionBefore(funcOp.getBody(), newFunc.getBody(), newFunc.getBody().end());
		if (failed(rewriter.convertRegionTypes(&newFunc.getBody(), *getTypeConverter(), &sigConv)))
			return failure();

		// 在入口块首部插入状态槽，记录所有运行时 C 调用的错误状态
		Block &entry = newFunc.getBody().front();
		OpBuilder::InsertionGuard guard(rewriter);
		rewriter.setInsertionPointToStart(&entry);
		auto ptrTy = LLVM::LLVMPointerType::get(getContext());
		auto i32Ty = rewriter.getI32Type();
		auto i64Ty = rewriter.getI64Type();
		Value c1 = rewriter.create<LLVM::ConstantOp>(funcOp.getLoc(), i64Ty, static_cast<int64_t>(1));
		Value statusSlot = rewriter.create<LLVM::AllocaOp>(funcOp.getLoc(), ptrTy, i32Ty, c1, /*alignment=*/4);
		Value c0 = rewriter.create<LLVM::ConstantOp>(funcOp.getLoc(), i32Ty, static_cast<int64_t>(0));
		rewriter.create<LLVM::StoreOp>(funcOp.getLoc(), c0, statusSlot);
		statusSlots[newFunc.getOperation()] = statusSlot;

		rewriter.eraseOp(funcOp);
		return success();
	}

	llvm::DenseMap<Operation *, Value> &statusSlots;
};

// arith.constant -> llvm.mlir.constant
struct ArithConstantLowering : public OpConversionPattern<arith::ConstantOp> {
	using OpConversionPattern::OpConversionPattern;

	LogicalResult matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		rewriter.replaceOpWithNewOp<LLVM::ConstantOp>(op, op.getType(), op.getValue());
		return success();
	}
};

// func.return -> 从 %status_slot 读出最终错误码并 llvm.return
struct ReturnToLLVMLowering : public OpConversionPattern<func::ReturnOp> {
	ReturnToLLVMLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto parentFunc = op->getParentOfType<LLVM::LLVMFuncOp>();
        Value retVal = adaptor.getOperands()[0]; // 兜底值
		auto it = statusSlots.find(parentFunc.getOperation()); // 查找对应的 %status_slot
		if (it != statusSlots.end()) {
			retVal = rewriter.create<LLVM::LoadOp>(op.getLoc(), rewriter.getI32Type(), it->second);
		}
		rewriter.replaceOpWithNewOp<LLVM::ReturnOp>(op, ValueRange{retVal});
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.get_weight -> 全局字符串 + 栈上 void* 槽 + llvm.call @kw_rt_lookup_weight + llvm.load
struct RTGetWeightLowering : public OpConversionPattern<kw_rt::GetWeightOp> {
	RTGetWeightLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::GetWeightOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Location loc = op.getLoc(); // 源码位置 
		ModuleOp module = op->getParentOfType<ModuleOp>(); // 所属顶层
		// LLVM 类型
		auto ptrTy = LLVM::LLVMPointerType::get(getContext());
		auto i32Ty = rewriter.getI32Type();
		auto i64Ty = rewriter.getI64Type();

		LLVM::LLVMFuncOp callee = getOrDeclareExternFunc( // 查声明
			module, rewriter, loc, "kw_rt_lookup_weight", i32Ty, {ptrTy, ptrTy, ptrTy});
		Value namePtr = getOrCreateCStringPtr(module, rewriter, loc, op.getName());
		Value c1 = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, static_cast<int64_t>(1));
		// 在栈上开一个 void* 格子作为 out_ptr（void**），接收查出来的 GPU 权重裸指针
		Value outSlot = rewriter.create<LLVM::AllocaOp>(loc, ptrTy, ptrTy, c1, /*alignment=*/8);

		// 调用 callee 并传入三个实参：权重表句柄，权重名指针，栈上槽位地址
		auto call = rewriter.create<LLVM::CallOp>(
			loc, callee, ValueRange{adaptor.getWeights(), namePtr, outSlot});
		accumulateStatus(rewriter, loc, statusSlots, op, call.getResult()); // 攒错误码

		// 用 LoadOp 从 outSlot 把这个 !llvm.ptr 裸指针读出来，存进 devPtr
		Value devPtr = rewriter.create<LLVM::LoadOp>(loc, ptrTy, outSlot);
		// 把原来 kw_rt.get_weight 算子产出的结果，全部替换成 devPtr，随后旧算子会被移除
		rewriter.replaceOp(op, devPtr);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.alloc -> 栈上 void* 槽 + llvm.call @kw_rt_alloc + llvm.load
struct RTAllocLowering : public OpConversionPattern<kw_rt::AllocOp> {
	RTAllocLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::AllocOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Location loc = op.getLoc();
		ModuleOp module = op->getParentOfType<ModuleOp>();
		auto ptrTy = LLVM::LLVMPointerType::get(getContext());
		auto i32Ty = rewriter.getI32Type();
		auto i64Ty = rewriter.getI64Type();

		// 从原 Op 的 !kw_rt.buffer 类型中取出静态形状，算出精确字节数。
		auto bufTy = llvm::cast<kw_rt::BufferType>(op.getResult().getType());
		int64_t nbytes = computeTensorBytes(bufTy.getTensorType());

		LLVM::LLVMFuncOp callee = getOrDeclareExternFunc( 
			module, rewriter, loc, "kw_rt_alloc", i32Ty, {i64Ty, ptrTy, ptrTy});
		Value vBytes = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, nbytes);
		Value c1 = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, static_cast<int64_t>(1));
		Value outSlot = rewriter.create<LLVM::AllocaOp>(loc, ptrTy, ptrTy, c1, /*alignment=*/8);

		auto call = rewriter.create<LLVM::CallOp>(
			loc, callee, ValueRange{vBytes, adaptor.getStream(), outSlot});
		accumulateStatus(rewriter, loc, statusSlots, op, call.getResult());

		Value devPtr = rewriter.create<LLVM::LoadOp>(loc, ptrTy, outSlot);
		rewriter.replaceOp(op, devPtr);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.dealloc -> llvm.call @kw_rt_free
struct RTDeallocLowering : public OpConversionPattern<kw_rt::DeallocOp> {
	RTDeallocLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::DeallocOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Location loc = op.getLoc();
		ModuleOp module = op->getParentOfType<ModuleOp>();
		auto ptrTy = LLVM::LLVMPointerType::get(getContext());
		auto i32Ty = rewriter.getI32Type();

		LLVM::LLVMFuncOp callee = getOrDeclareExternFunc(
			module, rewriter, loc, "kw_rt_free", i32Ty, {ptrTy, ptrTy});
		auto call = rewriter.create<LLVM::CallOp>(
			loc, callee, ValueRange{adaptor.getBuffer(), adaptor.getStream()});
		accumulateStatus(rewriter, loc, statusSlots, op, call.getResult());

		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.workspace_view -> 字节级 llvm.getelementptr（0 偏移直接透传基址，避免冗余指令）
struct RTWorkspaceViewLowering : public OpConversionPattern<kw_rt::WorkspaceViewOp> {
	using OpConversionPattern::OpConversionPattern;

	LogicalResult matchAndRewrite(kw_rt::WorkspaceViewOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		const int64_t offset = op.getOffset();
		// 先处理偏移为 0 的情况
		if (offset == 0) {
			rewriter.replaceOp(op, adaptor.getWorkspace());
			return success();
		}
		auto ptrTy = LLVM::LLVMPointerType::get(getContext()); // 计算结果的类型
		auto i8Ty = rewriter.getI8Type(); // 决定每向前移动一个单位，要跨过多少字节
		auto i64Ty = rewriter.getI64Type(); // 偏移值类型
		// MLIR 18 的 GEPArg 常量构造只接受 int32_t；传 i64 Value 既无截断风险又支持 >2 GiB 偏移。
		Value vOffset = rewriter.create<LLVM::ConstantOp>(op.getLoc(), i64Ty, offset);
		Value slicePtr = rewriter.create<LLVM::GEPOp>(
			op.getLoc(), ptrTy, i8Ty, adaptor.getWorkspace(), ArrayRef<LLVM::GEPArg>{vOffset});
		rewriter.replaceOp(op, slicePtr);
		return success();
	}
};

// kw_rt.reshape_view -> 零指令透传底层设备裸指针（新形状由下游算子在栈打包 KwTensorDesc 时填入）
struct RTReshapeViewLowering : public OpConversionPattern<kw_rt::ReshapeViewOp> {
	using OpConversionPattern::OpConversionPattern;

	LogicalResult matchAndRewrite(kw_rt::ReshapeViewOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		rewriter.replaceOp(op, adaptor.getInput());
		return success();
	}
};

// kw_rt.gemm -> 栈打包 3 个 KwTensorDesc + llvm.call @kw_rt_gemm
struct RTGemmLowering : public OpConversionPattern<kw_rt::GemmOp> {
	RTGemmLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::GemmOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Location loc = op.getLoc();
		ModuleOp module = op->getParentOfType<ModuleOp>();
		auto ptrTy = LLVM::LLVMPointerType::get(getContext());
		auto i32Ty = rewriter.getI32Type();

		// 经典 MLIR 写法：老 Op 提供 !kw_rt.buffer 的静态形状，adaptor 提供降级后的 !llvm.ptr 裸指针
		auto lhsTy = llvm::cast<kw_rt::BufferType>(op.getLhs().getType()).getTensorType();
		auto rhsTy = llvm::cast<kw_rt::BufferType>(op.getRhs().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();

		// 在栈上分配并填好 A，B，C 三个 80 字节的 KwTensorDesc 结构体，并拿到其栈指针
		Value descA = emitTensorDescOnStack(rewriter, loc, adaptor.getLhs(), lhsTy);
		Value descB = emitTensorDescOnStack(rewriter, loc, adaptor.getRhs(), rhsTy);
		Value descC = emitTensorDescOnStack(rewriter, loc, adaptor.getDst(), dstTy);

		Value vTransB = rewriter.create<LLVM::ConstantOp>(
			loc, i32Ty, static_cast<int64_t>(op.getTransposeB() ? 1 : 0));
		Value vCand = rewriter.create<LLVM::ConstantOp>(
			loc, i32Ty, static_cast<int64_t>(encodeGemmCandidate(op.getCandidate())));

		LLVM::LLVMFuncOp callee = getOrDeclareExternFunc(
			module, rewriter, loc, "kw_rt_gemm", i32Ty,
			{ptrTy, ptrTy, ptrTy, i32Ty, i32Ty, ptrTy});
		auto call = rewriter.create<LLVM::CallOp>(
			loc, callee, ValueRange{descA, descB, descC, vTransB, vCand, adaptor.getStream()});
		accumulateStatus(rewriter, loc, statusSlots, op, call.getResult());

		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.bias_add -> 栈打包 3 个 KwTensorDesc + llvm.call @kw_rt_bias_add
struct RTBiasAddLowering : public OpConversionPattern<kw_rt::BiasAddOp> {
	RTBiasAddLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::BiasAddOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Location loc = op.getLoc();
		ModuleOp module = op->getParentOfType<ModuleOp>();
		auto ptrTy = LLVM::LLVMPointerType::get(getContext());
		auto i32Ty = rewriter.getI32Type();

		auto inTy = llvm::cast<kw_rt::BufferType>(op.getInput().getType()).getTensorType();
		auto biasTy = llvm::cast<kw_rt::BufferType>(op.getBias().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();

		Value descIn = emitTensorDescOnStack(rewriter, loc, adaptor.getInput(), inTy);
		Value descBias = emitTensorDescOnStack(rewriter, loc, adaptor.getBias(), biasTy);
		Value descDst = emitTensorDescOnStack(rewriter, loc, adaptor.getDst(), dstTy);

		LLVM::LLVMFuncOp callee = getOrDeclareExternFunc(
			module, rewriter, loc, "kw_rt_bias_add", i32Ty, {ptrTy, ptrTy, ptrTy, ptrTy});
		auto call = rewriter.create<LLVM::CallOp>(
			loc, callee, ValueRange{descIn, descBias, descDst, adaptor.getStream()});
		accumulateStatus(rewriter, loc, statusSlots, op, call.getResult());

		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.relu -> 栈打包 2 个 KwTensorDesc + llvm.call @kw_rt_relu
struct RTReluLowering : public OpConversionPattern<kw_rt::ReluOp> {
	RTReluLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::ReluOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Location loc = op.getLoc();
		ModuleOp module = op->getParentOfType<ModuleOp>();
		auto ptrTy = LLVM::LLVMPointerType::get(getContext());
		auto i32Ty = rewriter.getI32Type();

		auto inTy = llvm::cast<kw_rt::BufferType>(op.getInput().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();

		Value descIn = emitTensorDescOnStack(rewriter, loc, adaptor.getInput(), inTy);
		Value descDst = emitTensorDescOnStack(rewriter, loc, adaptor.getDst(), dstTy);

		LLVM::LLVMFuncOp callee = getOrDeclareExternFunc(
			module, rewriter, loc, "kw_rt_relu", i32Ty, {ptrTy, ptrTy, ptrTy});
		auto call = rewriter.create<LLVM::CallOp>(
			loc, callee, ValueRange{descIn, descDst, adaptor.getStream()});
		accumulateStatus(rewriter, loc, statusSlots, op, call.getResult());

		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.cast -> 栈打包 2 个 KwTensorDesc + llvm.call @kw_rt_cast
struct RTCastLowering : public OpConversionPattern<kw_rt::CastOp> {
	RTCastLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::CastOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Location loc = op.getLoc();
		ModuleOp module = op->getParentOfType<ModuleOp>();
		auto ptrTy = LLVM::LLVMPointerType::get(getContext());
		auto i32Ty = rewriter.getI32Type();

		auto inTy = llvm::cast<kw_rt::BufferType>(op.getInput().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();

		Value descIn = emitTensorDescOnStack(rewriter, loc, adaptor.getInput(), inTy);
		Value descDst = emitTensorDescOnStack(rewriter, loc, adaptor.getDst(), dstTy);

		LLVM::LLVMFuncOp callee = getOrDeclareExternFunc(
			module, rewriter, loc, "kw_rt_cast", i32Ty, {ptrTy, ptrTy, ptrTy});
		auto call = rewriter.create<LLVM::CallOp>(
			loc, callee, ValueRange{descIn, descDst, adaptor.getStream()});
		accumulateStatus(rewriter, loc, statusSlots, op, call.getResult());

		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.bias_relu -> 栈打包 3 个 KwTensorDesc + llvm.call @kw_rt_bias_relu
struct RTBiasReluLowering : public OpConversionPattern<kw_rt::BiasReluOp> {
	RTBiasReluLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::BiasReluOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Location loc = op.getLoc();
		ModuleOp module = op->getParentOfType<ModuleOp>();
		auto ptrTy = LLVM::LLVMPointerType::get(getContext());
		auto i32Ty = rewriter.getI32Type();

		auto inTy = llvm::cast<kw_rt::BufferType>(op.getInput().getType()).getTensorType();
		auto biasTy = llvm::cast<kw_rt::BufferType>(op.getBias().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();

		Value descIn = emitTensorDescOnStack(rewriter, loc, adaptor.getInput(), inTy);
		Value descBias = emitTensorDescOnStack(rewriter, loc, adaptor.getBias(), biasTy);
		Value descDst = emitTensorDescOnStack(rewriter, loc, adaptor.getDst(), dstTy);

		LLVM::LLVMFuncOp callee = getOrDeclareExternFunc(
			module, rewriter, loc, "kw_rt_bias_relu", i32Ty, {ptrTy, ptrTy, ptrTy, ptrTy});
		auto call = rewriter.create<LLVM::CallOp>(
			loc, callee, ValueRange{descIn, descBias, descDst, adaptor.getStream()});
		accumulateStatus(rewriter, loc, statusSlots, op, call.getResult());

		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.bias_relu_cast -> 栈打包 3 个 KwTensorDesc + llvm.call @kw_rt_bias_relu_cast
struct RTBiasReluCastLowering : public OpConversionPattern<kw_rt::BiasReluCastOp> {
	RTBiasReluCastLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::BiasReluCastOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto inTy = llvm::cast<kw_rt::BufferType>(op.getInput().getType()).getTensorType();
		auto biasTy = llvm::cast<kw_rt::BufferType>(op.getBias().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();
		emitBinaryTensorCall(op, adaptor.getInput(), inTy, adaptor.getBias(), biasTy,
			adaptor.getDst(), dstTy, adaptor.getStream(), "kw_rt_bias_relu_cast",
			statusSlots, rewriter);
		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.silu -> 栈打包 2 个 KwTensorDesc + llvm.call @kw_rt_silu
struct RTSiluLowering : public OpConversionPattern<kw_rt::SiluOp> {
	RTSiluLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::SiluOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto inTy = llvm::cast<kw_rt::BufferType>(op.getInput().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();
		emitUnaryTensorCall(op, adaptor.getInput(), inTy, adaptor.getDst(), dstTy,
			adaptor.getStream(), "kw_rt_silu", statusSlots, rewriter);
		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.mul -> 栈打包 3 个 KwTensorDesc + llvm.call @kw_rt_mul
struct RTMulLowering : public OpConversionPattern<kw_rt::MulOp> {
	RTMulLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::MulOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto lhsTy = llvm::cast<kw_rt::BufferType>(op.getLhs().getType()).getTensorType();
		auto rhsTy = llvm::cast<kw_rt::BufferType>(op.getRhs().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();
		emitBinaryTensorCall(op, adaptor.getLhs(), lhsTy, adaptor.getRhs(), rhsTy,
			adaptor.getDst(), dstTy, adaptor.getStream(), "kw_rt_mul", statusSlots, rewriter);
		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.add -> 栈打包 3 个 KwTensorDesc + llvm.call @kw_rt_add
struct RTAddLowering : public OpConversionPattern<kw_rt::AddOp> {
	RTAddLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::AddOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto lhsTy = llvm::cast<kw_rt::BufferType>(op.getLhs().getType()).getTensorType();
		auto rhsTy = llvm::cast<kw_rt::BufferType>(op.getRhs().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();
		emitBinaryTensorCall(op, adaptor.getLhs(), lhsTy, adaptor.getRhs(), rhsTy,
			adaptor.getDst(), dstTy, adaptor.getStream(), "kw_rt_add", statusSlots, rewriter);
		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.silu_mul -> 栈打包 3 个 KwTensorDesc + llvm.call @kw_rt_silu_mul
struct RTSiluMulLowering : public OpConversionPattern<kw_rt::SiluMulOp> {
	RTSiluMulLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::SiluMulOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto gateTy = llvm::cast<kw_rt::BufferType>(op.getGate().getType()).getTensorType();
		auto upTy = llvm::cast<kw_rt::BufferType>(op.getUp().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();
		emitBinaryTensorCall(op, adaptor.getGate(), gateTy, adaptor.getUp(), upTy,
			adaptor.getDst(), dstTy, adaptor.getStream(), "kw_rt_silu_mul", statusSlots, rewriter);
		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.softmax -> 栈打包 2 个 KwTensorDesc + llvm.call @kw_rt_softmax
struct RTSoftmaxLowering : public OpConversionPattern<kw_rt::SoftmaxOp> {
	RTSoftmaxLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::SoftmaxOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto inTy = llvm::cast<kw_rt::BufferType>(op.getInput().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();
		emitUnaryTensorCall(op, adaptor.getInput(), inTy, adaptor.getDst(), dstTy,
			adaptor.getStream(), "kw_rt_softmax", statusSlots, rewriter);
		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// kw_rt.transpose -> 栈打包 2 个 KwTensorDesc + [4 x i32] perm + llvm.call @kw_rt_transpose
struct RTTransposeLowering : public OpConversionPattern<kw_rt::TransposeOp> {
	RTTransposeLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, Value> &slots)
		: OpConversionPattern(tc, ctx), statusSlots(slots) {}

	LogicalResult matchAndRewrite(kw_rt::TransposeOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Location loc = op.getLoc();
		ModuleOp module = op->getParentOfType<ModuleOp>();
		auto ptrTy = LLVM::LLVMPointerType::get(getContext());
		auto i32Ty = rewriter.getI32Type();
		auto i64Ty = rewriter.getI64Type();

		auto inTy = llvm::cast<kw_rt::BufferType>(op.getInput().getType()).getTensorType();
		auto dstTy = llvm::cast<kw_rt::BufferType>(op.getDst().getType()).getTensorType();
		Value descIn = emitTensorDescOnStack(rewriter, loc, adaptor.getInput(), inTy);
		Value descDst = emitTensorDescOnStack(rewriter, loc, adaptor.getDst(), dstTy);

		// 置换数组固定按 4 个 i32 在主机栈上分配并传入，避免运行期堆分配且对 CUDA Graph 友好。
		auto permArrTy = LLVM::LLVMArrayType::get(i32Ty, 4);
		Value c1 = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, static_cast<int64_t>(1));
		Value permPtr = rewriter.create<LLVM::AllocaOp>(loc, ptrTy, permArrTy, c1, /*alignment=*/4);
		ArrayRef<int64_t> perm = op.getPerm();
		for (int32_t i = 0; i < 4; ++i) {
			const int64_t val = (i < static_cast<int32_t>(perm.size())) ? perm[i] : i;
			Value slot = rewriter.create<LLVM::GEPOp>(
				loc, ptrTy, permArrTy, permPtr, ArrayRef<LLVM::GEPArg>{0, i});
			Value vAxis = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, val);
			rewriter.create<LLVM::StoreOp>(loc, vAxis, slot);
		}

		LLVM::LLVMFuncOp callee = getOrDeclareExternFunc(
			module, rewriter, loc, "kw_rt_transpose", i32Ty,
			{ptrTy, ptrTy, ptrTy, ptrTy});
		auto call = rewriter.create<LLVM::CallOp>(
			loc, callee, ValueRange{descIn, descDst, permPtr, adaptor.getStream()});
		accumulateStatus(rewriter, loc, statusSlots, op, call.getResult());

		rewriter.eraseOp(op);
		return success();
	}

	const llvm::DenseMap<Operation *, Value> &statusSlots;
};

// 生成 model.so 对外唯一导出的 C 入口：
//   int32_t kw_model_forward(const KwTensorDesc* inputs, int32_t num_inputs,
//                            const KwTensorDesc* outputs, int32_t num_outputs,
//                            const KwWeightTable* weights,
//                            void* workspace, int64_t workspace_bytes,
//                            void* stream)
// 生成 model.so 对外唯一导出的 C 入口：
//   int32_t kw_model_forward(const KwTensorDesc* inputs, int32_t num_inputs,
//                            const KwTensorDesc* outputs, int32_t num_outputs,
//                            const KwWeightTable* weights,
//                            void* workspace, int64_t workspace_bytes,
//                            void* stream)
static void emitModelForwardWrapper(ModuleOp module, LLVM::LLVMFuncOp targetFunc,
	int32_t numInputs, int32_t numOutputs, int64_t requiredWorkspaceBytes) {
	MLIRContext *ctx = module.getContext();
	Location loc = targetFunc.getLoc();
	OpBuilder builder(ctx);
    // builder 放到 module 末尾，在顶层追加这个对外包装函数
	builder.setInsertionPointToEnd(module.getBody());

	auto ptrTy = LLVM::LLVMPointerType::get(ctx);
	auto i32Ty = IntegerType::get(ctx, 32);
	auto i64Ty = IntegerType::get(ctx, 64);
	LLVM::LLVMStructType descTy = getTensorDescStructType(ctx);

	auto wrapperTy = LLVM::LLVMFunctionType::get(
		i32Ty, {ptrTy, i32Ty, ptrTy, i32Ty, ptrTy, ptrTy, i64Ty, ptrTy}); // 对应对外暴露的 C 入口的参数列表
	auto wrapper = builder.create<LLVM::LLVMFuncOp>(
		loc, "kw_model_forward", wrapperTy, LLVM::Linkage::External);

	Block *entry = wrapper.addEntryBlock(); // 入口块，负责拿参数并做检查
	Block *okBlock = wrapper.addBlock(); // 参数个数合法时走 okBlock：拆描述符，调内部函数
	Block *errBlock = wrapper.addBlock(); // 参数个数不对时走 errBlock：返回错误码

    // entry 块：校验 num_inputs == expected && num_outputs == expected，不符直接跳 errBlock
	builder.setInsertionPointToStart(entry); // 把 builder 放到 module 末尾，准备在顶层追加这个对外包装函数
	Value inputsPtr = entry->getArgument(0);
	Value numInArg = entry->getArgument(1);
	Value outputsPtr = entry->getArgument(2);
	Value numOutArg = entry->getArgument(3);
	Value weightsPtr = entry->getArgument(4);
	Value workspacePtr = entry->getArgument(5);
	Value workspaceBytesArg = entry->getArgument(6);
	Value streamPtr = entry->getArgument(7);

	Value expIn = builder.create<LLVM::ConstantOp>(loc, i32Ty, static_cast<int64_t>(numInputs));
	Value expOut = builder.create<LLVM::ConstantOp>(loc, i32Ty, static_cast<int64_t>(numOutputs));

	Value badIn = builder.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, numInArg, expIn); // numInArg != expIn?
	Value badOut = builder.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, numOutArg, expOut); // numOutArg != expIn?
    
	Value anyBad = builder.create<LLVM::OrOp>(loc, badIn, badOut); // badIn | badOut

	// 静态显存规划模式（requiredWorkspaceBytes > 0）不存在运行期动态回退，必须在入口拦截非法 Workspace。
	if (requiredWorkspaceBytes > 0) {
		Value wsInt = builder.create<LLVM::PtrToIntOp>(loc, i64Ty, workspacePtr);
		Value c0 = builder.create<LLVM::ConstantOp>(loc, i64Ty, static_cast<int64_t>(0));
		Value cReq = builder.create<LLVM::ConstantOp>(loc, i64Ty, requiredWorkspaceBytes);
		Value cMask = builder.create<LLVM::ConstantOp>(loc, i64Ty, static_cast<int64_t>(255));

		Value wsIsNull = builder.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq, wsInt, c0);
		// 用有符号 slt 而非无符号 ult，确保负数容量（如 -1）也能被准确拦截。
		Value wsTooSmall = builder.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::slt, workspaceBytesArg, cReq);
		Value lowBits = builder.create<LLVM::AndOp>(loc, wsInt, cMask);
		Value wsUnaligned = builder.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne, lowBits, c0);

		Value wsBad = builder.create<LLVM::OrOp>(loc, wsIsNull, wsTooSmall);
		wsBad = builder.create<LLVM::OrOp>(loc, wsBad, wsUnaligned);
		anyBad = builder.create<LLVM::OrOp>(loc, anyBad, wsBad);
	}

	builder.create<LLVM::CondBrOp>(loc, anyBad, errBlock, okBlock); // 类似三元运算符，1 则 errBlock，否则 okBlock

	// errBlock：返回 KW_ERR_INVALID_ARG (1)
	builder.setInsertionPointToStart(errBlock);
	Value errCode = builder.create<LLVM::ConstantOp>(
		loc, i32Ty, static_cast<int64_t>(KW_ERR_INVALID_ARG)); // 在 errBlock 开头，生成一个常量
	builder.create<LLVM::ReturnOp>(loc, ValueRange{errCode}); // 拦截返回

	// okBlock：拆出输入/输出裸指针，连同 weights、workspace 与 stream 一起转调内部函数
	builder.setInsertionPointToStart(okBlock);
	SmallVector<Value> callArgs;
	for (int32_t i = 0; i < numInputs; ++i) {
		Value fieldDataPtr = builder.create<LLVM::GEPOp>(
			// 在第 i 个 KwTensorDesc 中取出第 0 个字段
			loc, ptrTy, descTy, inputsPtr, ArrayRef<LLVM::GEPArg>{i, 0});
		callArgs.push_back(builder.create<LLVM::LoadOp>(loc, ptrTy, fieldDataPtr));
	}
	for (int32_t j = 0; j < numOutputs; ++j) {
		Value fieldDataPtr = builder.create<LLVM::GEPOp>(
            // 在第 i 个 KwTensorDesc 中取出第 0 个字段
			loc, ptrTy, descTy, outputsPtr, ArrayRef<LLVM::GEPArg>{j, 0});
		callArgs.push_back(builder.create<LLVM::LoadOp>(loc, ptrTy, fieldDataPtr)); // 读 !llvm.ptr
	}
	callArgs.push_back(weightsPtr);
	callArgs.push_back(workspacePtr);
	callArgs.push_back(streamPtr);

	auto call = builder.create<LLVM::CallOp>(loc, targetFunc, callArgs); // 拿到 i32 返回码
    // 把内部函数执行完的最终状态码直接作为 kw_model_forward 的返回值
	builder.create<LLVM::ReturnOp>(loc, ValueRange{call.getResult()});
}

struct LowerKWRTToLLVMPass
	: public PassWrapper<LowerKWRTToLLVMPass, OperationPass<ModuleOp>> {
	MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerKWRTToLLVMPass)

	StringRef getArgument() const final { 
		return "kw-lower-to-llvm"; 
	}

	StringRef getDescription() const final {
		return "Lower kw_rt dialect to LLVM dialect with KwTensorDesc ABI and kw_model_forward";
	}

	void getDependentDialects(DialectRegistry &registry) const override {
		registry.insert<LLVM::LLVMDialect>();
	}

	void runOnOperation() override {
		ModuleOp module = getOperation(); // 整个模块 module
		MLIRContext *ctx = &getContext(); // 对应的 MLIRContext

		KWRTToLLVMTypeConverter typeConverter(ctx); // 实例化类型转换器

		// 划定合法/非法边界
		ConversionTarget target(*ctx);
		target.addIllegalDialect<kw_rt::KWRTDialect, func::FuncDialect, arith::ArithDialect>();
		target.addLegalDialect<LLVM::LLVMDialect>();
		target.addLegalOp<ModuleOp>();

		// 准备 statusSlots 表：记录每个 LLVM::LLVMFuncOp 对应的 %status_slot 指针
		llvm::DenseMap<Operation *, Value> statusSlots; 
		// 注册改写 Pattern
		RewritePatternSet patterns(ctx);
		patterns.add<FuncToLLVMLowering>(typeConverter, ctx, statusSlots); // func.func -> llvm.func
		patterns.add<ArithConstantLowering, 
					RTWorkspaceViewLowering, 
					RTReshapeViewLowering>(typeConverter, ctx); // arith.constant -> LLVM::ConstantOp
		patterns.add<
			ReturnToLLVMLowering, RTGetWeightLowering, RTAllocLowering,RTDeallocLowering, 
			RTGemmLowering, RTBiasAddLowering, RTReluLowering, RTCastLowering, RTBiasReluLowering,
			RTBiasReluCastLowering, RTSiluLowering, RTMulLowering, RTAddLowering, 
			RTSiluMulLowering, RTSoftmaxLowering, RTTransposeLowering
			>(typeConverter, ctx, statusSlots);

		// 跑全量转换 applyFullConversion，失败就标记 Pass 失败并提前返回
		if (failed(applyFullConversion(module, target, std::move(patterns)))) {
			signalPassFailure();
			return;
		}

		// 全量转换通过后，若模块中存在带 kw.num_inputs / kw.num_outputs 的主入口函数（优先 @forward），生成统一 C 包装
		LLVM::LLVMFuncOp entryFunc = module.lookupSymbol<LLVM::LLVMFuncOp>("forward"); // 找名叫 forward 的函数
		// 兜底检查：
		if (!entryFunc) { 
			// 如果没找到，就遍历模块里所有的 LLVM::LLVMFuncOp
			// 挑第一个不是外部声明（!fn.isExternal()，即有函数体的内部定义）且带有 "kw.num_inputs" 属性的函数作为 entryFunc
			for (LLVM::LLVMFuncOp fn : module.getOps<LLVM::LLVMFuncOp>()) {
				if (!fn.isExternal() && fn->hasAttr("kw.num_inputs")) {
					entryFunc = fn;
					break;
				}
			}
		}
		// 读取输入/输出数量与 Workspace 容量，删掉临时属性，生成 C 包装
		if (entryFunc && entryFunc->hasAttr("kw.num_inputs") && entryFunc->hasAttr("kw.num_outputs")) {
			int32_t numIn = llvm::cast<IntegerAttr>(entryFunc->getAttr("kw.num_inputs")).getInt();
			int32_t numOut = llvm::cast<IntegerAttr>(entryFunc->getAttr("kw.num_outputs")).getInt();
			int64_t reqWsBytes = 0;
			// 将函数降级到 LLVM Dialect 时，把这个属性从原函数透传给新函数
			if (auto wsAttr = entryFunc->getAttr("kw.workspace_bytes")) { 
				reqWsBytes = llvm::cast<IntegerAttr>(wsAttr).getInt(); // 生成外部入口之前，将属性读入
				entryFunc->removeAttr("kw.workspace_bytes"); // 从内部函数上删除临时属性
			}
			// 清理内部临时属性，保证 mlir-translate 导出 LLVM IR 时无未知属性警告
			entryFunc->removeAttr("kw.num_inputs");
			entryFunc->removeAttr("kw.num_outputs");
			emitModelForwardWrapper(module, entryFunc, numIn, numOut, reqWsBytes);
		}
	}
};

} // namespace

void registerLowerKWRTToLLVMPass() {
	PassRegistration<LowerKWRTToLLVMPass>();
}

} // namespace mlir::kw
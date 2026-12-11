#include "KernelWeave/Dialect/KW/KWDialect.h"
#include "KernelWeave/Dialect/KW/KWOps.h"
#include "KernelWeave/Dialect/KWRT/KWRTDialect.h"
#include "KernelWeave/Dialect/KWRT/KWRTOps.h"
#include "KernelWeave/Dialect/KWRT/KWRTTypes.h"
#include "KernelWeave/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::kw {
namespace {

// 预分析结果：记录每个函数原始输入/输出个数，以及哪个计算 Op 直接产出最终返回值。
struct FuncLoweringInfo {
	unsigned numInputs = 0;
	unsigned numOutputs = 0;
	// 若某个计算 Op 的唯一使用者就是 func.return 的第 j 个操作数，则它可直接写入输出缓冲 %out_j。
	llvm::DenseMap<Operation *, unsigned> directOutputSlot;
};

// 第 1 次跨类型转换器：把纯逻辑 RankedTensorType 映射为 GPU 设备缓冲 !kw_rt.buffer。
struct KWRTTypeConverter : public TypeConverter {
	KWRTTypeConverter() {
		// 兜底规则：非 Tensor 类型（如 i32、已转换的 !kw_rt.*）保持原样。
		addConversion([](Type type) { return type; });
		addConversion([](RankedTensorType tensorType) -> Type {
			return kw_rt::BufferType::get(tensorType.getContext(), tensorType);
		});
	}
};

// 辅助函数：从已经改写过签名的函数入口基本块中取出 %weights、%stream 和第 j 个输出缓冲。
static Value getWeightsArg(Block *block) {
	return block->getArgument(block->getNumArguments() - 2);
}

static Value getStreamArg(Block *block) {
	return block->getArgument(block->getNumArguments() - 1);
}

// 决定当前计算 Op 的输出缓冲：直连 return 则复用调用方 %out_j，否则按流动态 alloc 中间缓冲。
static Value acquireDstBuffer(Operation *op, Type dstBufType,
	const FuncLoweringInfo &info, ConversionPatternRewriter &rewriter) {
	Block *block = op->getBlock();
	auto it = info.directOutputSlot.find(op);
	if (it != info.directOutputSlot.end()) {
		return block->getArgument(info.numInputs + it->second);
	}
	return rewriter.create<kw_rt::AllocOp>(op->getLoc(), dstBufType, getStreamArg(block));
}

// 1. 清除顶层 kw.weight 声明（权重元信息在降级前由 kwc.py 读取，运行期通过 %weights 表按名查找）。
struct WeightOpLowering : public OpConversionPattern<WeightOp> {
	using OpConversionPattern::OpConversionPattern;

	LogicalResult matchAndRewrite(WeightOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		rewriter.eraseOp(op);
		return success();
	}
};

// 2. 改写 func.func 签名为 DPS 形式：(%in..., %out..., %weights, %stream) -> i32。
struct FuncOpLowering : public OpConversionPattern<func::FuncOp> {
	FuncOpLowering(TypeConverter &tc, MLIRContext *ctx,
		llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(func::FuncOp funcOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		FunctionType oldTy = funcOp.getFunctionType();
		TypeConverter::SignatureConversion sigConv(oldTy.getNumInputs());

		SmallVector<Type> newInputs;
		// 2.1 原输入张量逐个通过 TypeConverter 转为 !kw_rt.buffer
		for (auto [idx, inTy] : llvm::enumerate(oldTy.getInputs())) {
			Type converted = getTypeConverter()->convertType(inTy);
			if (!converted)
				return failure();
			sigConv.addInputs(idx, converted);
			newInputs.push_back(converted);
		}
		// 2.2 原返回值追加到参数列表末尾作为调用方提供的输出缓冲 %out_0..%out_{N-1}
		for (Type resTy : oldTy.getResults()) {
			Type converted = getTypeConverter()->convertType(resTy);
			if (!converted)
				return failure();
			sigConv.addInputs(converted);
			newInputs.push_back(converted);
		}
		// 2.3 追加运行时权重表与 CUDA 流句柄参数
		Type wtTy = kw_rt::WeightTableType::get(getContext());
		Type stTy = kw_rt::StreamType::get(getContext());
		sigConv.addInputs(wtTy);
		sigConv.addInputs(stTy);
		newInputs.push_back(wtTy);
		newInputs.push_back(stTy);

		FunctionType newFnTy = rewriter.getFunctionType(newInputs, rewriter.getI32Type());

		// 同步把新签名应用到函数属性与函数体基本块参数（convertRegionTypes 完成 BlockArg 替换）。
		rewriter.modifyOpInPlace(funcOp, [&]() {
			funcOp.setType(newFnTy);
			funcOp->setAttr("kw.num_inputs", rewriter.getI32IntegerAttr(oldTy.getNumInputs()));
			funcOp->setAttr("kw.num_outputs", rewriter.getI32IntegerAttr(oldTy.getNumResults()));
		});
		if (failed(rewriter.convertRegionTypes(&funcOp.getBody(), *getTypeConverter(), &sigConv)))
			return failure();
		return success();
	}

	llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// 3. kw.get_weight @w1 -> kw_rt.get_weight %weights {name = "w1"}
struct GetWeightOpLowering : public OpConversionPattern<GetWeightOp> {
	using OpConversionPattern::OpConversionPattern;

	LogicalResult matchAndRewrite(GetWeightOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value weightsArg = getWeightsArg(op->getBlock());
		rewriter.replaceOpWithNewOp<kw_rt::GetWeightOp>(
			op, dstTy, weightsArg, op.getWeight());
		return success();
	}
};

// 4. kw.matmul -> [kw_rt.alloc] + kw_rt.gemm
struct MatMulOpLowering : public OpConversionPattern<MatMulOp> {
	MatMulOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(MatMulOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::GemmOp>(
			op.getLoc(), adaptor.getLhs(), adaptor.getRhs(), dst, stream,
			op.getTransposeBAttr(), op.getCandidateAttr());
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// 5. kw.bias_add -> [kw_rt.alloc] + kw_rt.bias_add
struct BiasAddOpLowering : public OpConversionPattern<BiasAddOp> {
	BiasAddOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(BiasAddOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::BiasAddOp>(
			op.getLoc(), adaptor.getInput(), adaptor.getBias(), dst, stream);
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// 6. kw.relu -> [kw_rt.alloc] + kw_rt.relu
struct ReluOpLowering : public OpConversionPattern<ReluOp> {
	ReluOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(ReluOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::ReluOp>(op.getLoc(), adaptor.getInput(), dst, stream);
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// 7. func.return %y -> func.return %c0_i32（状态码 0）
struct ReturnOpLowering : public OpConversionPattern<func::ReturnOp> {
	ReturnOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Block *block = op->getBlock();

		// 校验每个返回值都确实已经写入了对应的调用方输出缓冲 %out_j，避免漏拷贝导致静默错误。
		for (auto [idx, val] : llvm::enumerate(adaptor.getOperands())) {
			Value expectedOut = block->getArgument(info.numInputs + idx);
			if (val != expectedOut) {
				return op.emitOpError("V1 requires each returned tensor to be produced directly by a compute op");
			}
		}

		Value zero = rewriter.create<arith::ConstantOp>(
			op.getLoc(), rewriter.getI32IntegerAttr(0));
		rewriter.replaceOpWithNewOp<func::ReturnOp>(op, zero);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

struct LowerKWToKWRTPass
	: public PassWrapper<LowerKWToKWRTPass, OperationPass<ModuleOp>> {
	MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerKWToKWRTPass)

	StringRef getArgument() const final { return "kw-lower-to-rt"; }
	StringRef getDescription() const final {
		return "Lower kw graph dialect to kw_rt runtime dialect with explicit device buffers";
	}

	void getDependentDialects(DialectRegistry &registry) const override {
		registry.insert<kw_rt::KWRTDialect, arith::ArithDialect, func::FuncDialect>();
	}

	void runOnOperation() override {
		ModuleOp module = getOperation();
		MLIRContext *ctx = &getContext();

		// 阶段 A（只读预分析）：收集每个函数的输入输出个数，以及直连 return 的终结计算 Op。
		llvm::DenseMap<Operation *, FuncLoweringInfo> funcInfoMap;
		for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
			if (funcOp.getBody().getBlocks().size() != 1)
				continue;
			FuncLoweringInfo info;
			info.numInputs = funcOp.getNumArguments();
			info.numOutputs = funcOp.getNumResults();

			Block &entry = funcOp.getBody().front();
			if (auto retOp = llvm::dyn_cast<func::ReturnOp>(entry.getTerminator())) {
				for (auto [idx, operand] : llvm::enumerate(retOp.getOperands())) {
					Operation *defOp = operand.getDefiningOp();
					if (defOp && defOp->hasOneUse() &&
						llvm::isa<MatMulOp, BiasAddOp, ReluOp>(defOp)) {
						info.directOutputSlot[defOp] = idx;
					}
				}
			}
			funcInfoMap[funcOp.getOperation()] = std::move(info);
		}

		// 阶段 B（DialectConversion 全量降级）：把 kw 方言与函数签名彻底转换为 kw_rt。
		KWRTTypeConverter typeConverter;
		ConversionTarget target(*ctx);
		target.addIllegalDialect<KWDialect>();
		target.addLegalDialect<kw_rt::KWRTDialect, arith::ArithDialect>();
		target.addLegalOp<ModuleOp>();

		// func.func 只有完成 DPS 签名改写后才算合法。
		target.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp op) {
			FunctionType fnTy = op.getFunctionType();
			if (fnTy.getNumResults() != 1 || !fnTy.getResult(0).isInteger(32))
				return false;
			if (fnTy.getNumInputs() < 2)
				return false;
			return llvm::isa<kw_rt::WeightTableType>(fnTy.getInput(fnTy.getNumInputs() - 2)) &&
				llvm::isa<kw_rt::StreamType>(fnTy.getInput(fnTy.getNumInputs() - 1));
		});
		// func.return 只有返回单个 i32 状态码时才算合法。
		target.addDynamicallyLegalOp<func::ReturnOp>([](func::ReturnOp op) {
			return op.getNumOperands() == 1 && op.getOperand(0).getType().isInteger(32);
		});

		RewritePatternSet patterns(ctx);
		patterns.add<WeightOpLowering, GetWeightOpLowering>(typeConverter, ctx);
		patterns.add<FuncOpLowering>(typeConverter, ctx, funcInfoMap);
		patterns.add<MatMulOpLowering, BiasAddOpLowering, ReluOpLowering, ReturnOpLowering>(
			typeConverter, ctx, funcInfoMap);

		if (failed(applyFullConversion(module, target, std::move(patterns)))) {
			signalPassFailure();
			return;
		}

		// 阶段 C（生命周期闭合）：转换成功后，为每个 kw_rt.alloc 在 return 前逆序插入 kw_rt.dealloc。
		for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
			Block &entry = funcOp.getBody().front();
			Operation *terminator = entry.getTerminator();
			Value streamArg = getStreamArg(&entry);

			SmallVector<kw_rt::AllocOp> allocs;
			for (Operation &op : entry.getOperations()) {
				if (auto allocOp = llvm::dyn_cast<kw_rt::AllocOp>(&op))
					allocs.push_back(allocOp);
			}

			OpBuilder builder(terminator);
			for (auto it = allocs.rbegin(); it != allocs.rend(); ++it) {
				builder.create<kw_rt::DeallocOp>(it->getLoc(), it->getResult(), streamArg);
			}
		}
	}
};

} // namespace

void registerLowerKWToKWRTPass() {
	PassRegistration<LowerKWToKWRTPass>();
}

} // namespace mlir::kw
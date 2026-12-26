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

// 辅助函数：从已经改写过签名的函数入口基本块中取出 %weights 和 %stream
// 尾部参数固定顺序：..., %weights, %ws, %stream
static Value getWeightsArg(Block *block) {
	return block->getArgument(block->getNumArguments() - 3);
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

// 清除顶层 kw.weight 声明（权重元信息在降级前由 kwc.py 读取，运行期通过 %weights 表按名查找）。
struct WeightOpLowering : public OpConversionPattern<WeightOp> {
	using OpConversionPattern::OpConversionPattern;

	LogicalResult matchAndRewrite(WeightOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		rewriter.eraseOp(op);
		return success();
	}
};

// 改写 func.func 签名为 DPS 形式：(%in..., %out..., %weights, %stream) -> i32。
struct FuncOpLowering : public OpConversionPattern<func::FuncOp> {
	// 改写需要用到统计信息，所以需要 funcInfoMap
	FuncOpLowering(TypeConverter &tc, MLIRContext *ctx,
		llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(func::FuncOp funcOp, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		FunctionType oldTy = funcOp.getFunctionType();
		TypeConverter::SignatureConversion sigConv(oldTy.getNumInputs());

		SmallVector<Type> newInputs;
		// 原输入张量逐个通过 TypeConverter 转为 !kw_rt.buffer
		for (auto [idx, inTy] : llvm::enumerate(oldTy.getInputs())) {
			Type converted = getTypeConverter()->convertType(inTy); // 把 tensor 转成 !kw_rt.buffer<tensor<...>>
			if (!converted)
				return failure();
			sigConv.addInputs(idx, converted);
			newInputs.push_back(converted);
		}
		// 原返回值追加到参数列表末尾作为调用方提供的输出缓冲 %out_0..%out_{N-1}
		for (Type resTy : oldTy.getResults()) {
			Type converted = getTypeConverter()->convertType(resTy);
			if (!converted)
				return failure();
			sigConv.addInputs(converted);
			newInputs.push_back(converted);
		}
		// 追加运行时权重表与 CUDA 流句柄参数
		Type wtTy = kw_rt::WeightTableType::get(getContext());
		Type wsTy = kw_rt::WorkspaceType::get(getContext());
		Type stTy = kw_rt::StreamType::get(getContext());

		sigConv.addInputs(wtTy); // sigConv 用于同步调整函数体入口基本块参数
		sigConv.addInputs(wsTy);
		sigConv.addInputs(stTy);

		newInputs.push_back(wtTy); // newInputs 用于构造新的函数类型
		newInputs.push_back(wsTy);
		newInputs.push_back(stTy);

		FunctionType newFnTy = rewriter.getFunctionType(newInputs, rewriter.getI32Type());

		// 同步把新签名应用到函数属性与函数体基本块参数（convertRegionTypes 完成 BlockArg 替换）。
		rewriter.modifyOpInPlace(funcOp, [&]() {
			funcOp.setType(newFnTy);
			funcOp->setAttr("kw.num_inputs", rewriter.getI32IntegerAttr(oldTy.getNumInputs()));
			funcOp->setAttr("kw.num_outputs", rewriter.getI32IntegerAttr(oldTy.getNumResults()));
			// 默认为动态分配模式（workspace_bytes = 0）；若后续执行 PlanMemoryPass 会覆盖为实际容量。
			funcOp->setAttr("kw.workspace_bytes", rewriter.getI64IntegerAttr(0));
		});
		if (failed(rewriter.convertRegionTypes(&funcOp.getBody(), *getTypeConverter(), &sigConv)))
			return failure();
		return success();
	}

	// 在类内部留一个共享变量，供这个类自己的各个成员函数内部读写使用
	llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// kw.get_weight @w1 -> kw_rt.get_weight %weights {name = "w1"}
struct GetWeightOpLowering : public OpConversionPattern<GetWeightOp> {
	// 方法内无需用到 funcInfoMap，所以这里只需要继承父类构造函数即可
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

// kw.reshape -> kw_rt.reshape_view（零拷贝元数据重解释，不插入 alloc/dealloc）
struct ReshapeOpLowering : public OpConversionPattern<ReshapeOp> {
	using OpConversionPattern::OpConversionPattern;

	LogicalResult matchAndRewrite(ReshapeOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		rewriter.replaceOpWithNewOp<kw_rt::ReshapeViewOp>(
			op, dstTy, adaptor.getInput());
		return success();
	}
};

// kw.matmul -> [kw_rt.alloc] + kw_rt.gemm
struct MatMulOpLowering : public OpConversionPattern<MatMulOp> {
	MatMulOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(MatMulOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		// 找到当前 kw.matmul 属于哪一个 func.func
		auto funcOp = op->getParentOfType<func::FuncOp>();
		// 通过 funcOp 指针，查出对应的 FuncLoweringInfo
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		// 类型转换：kw.matmul -> !kw_rt.buffer<...>
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		// 决定结果写到哪里：目标传递 or 分配缓存
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		// 取出 %stream
		Value stream = getStreamArg(op->getBlock());

		// 替换旧算子：新建一条 kw_rt.gemm
		rewriter.create<kw_rt::GemmOp>(
			op.getLoc(), adaptor.getLhs(), adaptor.getRhs(), dst, stream, // adaptor 拿到的是已经转成 !kw_rt.buffer 的操作数
			op.getTransposeBAttr(), op.getCandidateAttr());
		// kw_rt.gemm 是把结果写进 dst 这块 buffer 里，不产生新的张量值，因此用 dst 替换 op
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// kw.bias_add -> [kw_rt.alloc] + kw_rt.bias_add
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

// kw.relu -> [kw_rt.alloc] + kw_rt.relu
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

// kw.cast -> [kw_rt.alloc] + kw_rt.cast
struct CastOpLowering : public OpConversionPattern<CastOp> {
	CastOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(CastOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::CastOp>(op.getLoc(), adaptor.getInput(), dst, stream);
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// kw.bias_relu -> [kw_rt.alloc] + kw_rt.bias_relu
struct BiasReluOpLowering : public OpConversionPattern<BiasReluOp> {
	BiasReluOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(BiasReluOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::BiasReluOp>(
			op.getLoc(), adaptor.getInput(), adaptor.getBias(), dst, stream);
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// kw.bias_relu_cast -> [kw_rt.alloc] + kw_rt.bias_relu_cast
struct BiasReluCastOpLowering : public OpConversionPattern<BiasReluCastOp> {
	BiasReluCastOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(BiasReluCastOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::BiasReluCastOp>(
			op.getLoc(), adaptor.getInput(), adaptor.getBias(), dst, stream);
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// kw.silu -> [kw_rt.alloc] + kw_rt.silu
struct SiluOpLowering : public OpConversionPattern<SiluOp> {
	SiluOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(SiluOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::SiluOp>(op.getLoc(), adaptor.getInput(), dst, stream);
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// kw.mul -> [kw_rt.alloc] + kw_rt.mul
struct MulOpLowering : public OpConversionPattern<MulOp> {
	MulOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(MulOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::MulOp>(
			op.getLoc(), adaptor.getLhs(), adaptor.getRhs(), dst, stream);
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// kw.add -> [kw_rt.alloc] + kw_rt.add
struct AddOpLowering : public OpConversionPattern<AddOp> {
	AddOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(AddOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::AddOp>(
			op.getLoc(), adaptor.getLhs(), adaptor.getRhs(), dst, stream);
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// kw.silu_mul -> [kw_rt.alloc] + kw_rt.silu_mul
struct SiluMulOpLowering : public OpConversionPattern<SiluMulOp> {
	SiluMulOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(SiluMulOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::SiluMulOp>(
			op.getLoc(), adaptor.getGate(), adaptor.getUp(), dst, stream);
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// kw.softmax -> [kw_rt.alloc] + kw_rt.softmax
struct SoftmaxOpLowering : public OpConversionPattern<SoftmaxOp> {
	SoftmaxOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(SoftmaxOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::SoftmaxOp>(op.getLoc(), adaptor.getInput(), dst, stream);
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// kw.transpose -> [kw_rt.alloc] + kw_rt.transpose
struct TransposeOpLowering : public OpConversionPattern<TransposeOp> {
	TransposeOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(TransposeOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Type dstTy = getTypeConverter()->convertType(op.getResult().getType());
		Value dst = acquireDstBuffer(op, dstTy, info, rewriter);
		Value stream = getStreamArg(op->getBlock());

		rewriter.create<kw_rt::TransposeOp>(
			op.getLoc(), adaptor.getInput(), dst, stream, op.getPermAttr());
		rewriter.replaceOp(op, dst);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

// func.return %y -> func.return %c0_i32（状态码 0）
struct ReturnOpLowering : public OpConversionPattern<func::ReturnOp> {
	ReturnOpLowering(TypeConverter &tc, MLIRContext *ctx,
		const llvm::DenseMap<Operation *, FuncLoweringInfo> &infoMap)
		: OpConversionPattern(tc, ctx), funcInfoMap(infoMap) {}

	LogicalResult matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
		ConversionPatternRewriter &rewriter) const override {
		auto funcOp = op->getParentOfType<func::FuncOp>();
		const FuncLoweringInfo &info = funcInfoMap.at(funcOp.getOperation());
		Block *block = op->getBlock(); // 拿到当前函数信息和所在的 Block

		// 校验每个返回值都确实已经写入了对应的调用方输出缓冲 %out_j，避免漏拷贝导致静默错误
		for (auto [idx, val] : llvm::enumerate(adaptor.getOperands())) { // 拿到原本要 return 的值
			Value expectedOut = block->getArgument(info.numInputs + idx); // 算出输出缓存参数的 Block 参数列表中的位置
			// 如果返回值不是期望的结果，分两种情况：
			if (val != expectedOut) {
				if (val.getType() != expectedOut.getType()) {
					return op.emitOpError("returned buffer type ") << val.getType()
						<< " does not match output buffer type " << expectedOut.getType();
				}
				rewriter.create<kw_rt::CastOp>(op.getLoc(), val, expectedOut, getStreamArg(block));
			}
		}

		// 造出一个常量 0（类型为 i32，因为 FuncOpLowering 已经把函数返回值类型改成了 i32）
		Value zero = rewriter.create<arith::ConstantOp>(op.getLoc(), rewriter.getI32IntegerAttr(0));
		// 改写 func.return：把原来的 func.return %y... 替换成 func.return %c0_i32
		rewriter.replaceOpWithNewOp<func::ReturnOp>(op, zero);
		return success();
	}

	const llvm::DenseMap<Operation *, FuncLoweringInfo> &funcInfoMap;
};

struct LowerKWToKWRTPass
	: public PassWrapper<LowerKWToKWRTPass, OperationPass<ModuleOp>> {
	MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerKWToKWRTPass)

	StringRef getArgument() const final { 
		return "kw-lower-to-rt"; 
	}

	StringRef getDescription() const final {
		return "Lower kw graph dialect to kw_rt runtime dialect with explicit device buffers";
	}

	void getDependentDialects(DialectRegistry &registry) const override {
		registry.insert<kw_rt::KWRTDialect, arith::ArithDialect, func::FuncDialect>();
	}

	void runOnOperation() override {
		ModuleOp module = getOperation(); // 当前 Pass 正在处理的顶层 ModuleOp
		MLIRContext *ctx = &getContext(); // 当前上下文

		// 1. 只读预分析：记录每个函数的输入输出个数，以及直连 return 的终结计算 Op
		llvm::DenseMap<Operation *, FuncLoweringInfo> funcInfoMap;
		for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
			if (funcOp.getBody().getBlocks().size() != 1) // 只处理单 Block，复杂的先跳过
				continue;
			// 记录改写前的输入和输出个数
			FuncLoweringInfo info;
			info.numInputs = funcOp.getNumArguments();
			info.numOutputs = funcOp.getNumResults();

			Block &entry = funcOp.getBody().front(); // 拿到函数体入口块的结束符 entry.getTerminator()
			if (auto retOp = llvm::dyn_cast<func::ReturnOp>(entry.getTerminator())) { // 判断是否为 func.return，不是就转换
				// 遍历每个要返回的值及其下标 idx
				for (auto [idx, operand] : llvm::enumerate(retOp.getOperands())) {
					// 找这个值是由哪个算子算出来的
					Operation *defOp = operand.getDefiningOp();
					// 只有当算子存在，结果只被 return 用了一次，且属于以下三个算子时候：
					if (defOp && defOp->hasOneUse() && 
					llvm::isa<
					MatMulOp, BiasAddOp, ReluOp, CastOp, BiasReluOp, BiasReluCastOp,
					SiluOp, MulOp, AddOp, SiluMulOp, SoftmaxOp, TransposeOp
					>(defOp)) {
						info.directOutputSlot[defOp] = idx; // 将结果直接写进第 idx 个输出缓冲 %out_idx，不造中间 buffer
					}
				}
			}
			// 用 std::move 把算好的单个函数信息搬进总表，有就覆盖，无就新增
			funcInfoMap[funcOp.getOperation()] = std::move(info);
		}

		// 2. ialectConversion 全量降级：把 kw 方言与函数签名彻底转换为 kw_rt
		KWRTTypeConverter typeConverter;
		ConversionTarget target(*ctx); // 转换目标规则表，用来判断某条算子现在能不能留在 IR 中
		target.addIllegalDialect<KWDialect>(); // kw 方言里的算子全部非法，必须全部改掉
		target.addLegalDialect<kw_rt::KWRTDialect, arith::ArithDialect>(); // kw_rt 和 arith 方言的算子合法
		target.addLegalOp<ModuleOp>(); // 最外层的 module 节点合法

		// func.func 只有完成 DPS 签名改写后才算合法
		target.addDynamicallyLegalOp<func::FuncOp>([](func::FuncOp op) {
			FunctionType fnTy = op.getFunctionType();
			// 返回值必须是单个 i32，且最后三个输入参数类型必须依次为 !kw_rt.weight_table、!kw_rt.workspace 和 !kw_rt.stream
			if (fnTy.getNumResults() != 1 || !fnTy.getResult(0).isInteger(32))
				return false;
			if (fnTy.getNumInputs() < 3)
				return false;
			return llvm::isa<kw_rt::WeightTableType>(fnTy.getInput(fnTy.getNumInputs() - 3)) &&
				llvm::isa<kw_rt::WorkspaceType>(fnTy.getInput(fnTy.getNumInputs() - 2)) &&
				llvm::isa<kw_rt::StreamType>(fnTy.getInput(fnTy.getNumInputs() - 1));
		});
		
		// func.return 只有返回单个 i32 状态码时才算合法。
		target.addDynamicallyLegalOp<func::ReturnOp>([](func::ReturnOp op) {
			// 操作数必须只有 1 个且类型是 i32
			return op.getNumOperands() == 1 && op.getOperand(0).getType().isInteger(32);
		});

		// 注册 Pattern 并启动转换
		RewritePatternSet patterns(ctx); // 收集所有改写规则的容器
		patterns.add<WeightOpLowering, GetWeightOpLowering, ReshapeOpLowering>(typeConverter, ctx);
		patterns.add<FuncOpLowering>(typeConverter, ctx, funcInfoMap);
		patterns.add<
			MatMulOpLowering, BiasAddOpLowering, ReluOpLowering, 
			CastOpLowering, BiasReluOpLowering, BiasReluCastOpLowering, SiluOpLowering, 
			MulOpLowering, AddOpLowering, SiluMulOpLowering, TransposeOpLowering,
			SoftmaxOpLowering, ReturnOpLowering
			>(typeConverter, ctx, funcInfoMap);

		// 如果在转换的过程中遇到不合法的算子没被改掉、或者某个 Pattern 返回 failure()
		if (failed(applyFullConversion(module, target, std::move(patterns)))) {
			signalPassFailure(); // 调 signalPassFailure() 标记这个 Pass 失败并提前返回
			return;
		}

		// 3. 生命周期结束：转换成功后，为每个 kw_rt.alloc 在 return 前逆序插入 kw_rt.dealloc
		for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) { 
			Block &entry = funcOp.getBody().front(); // 转换成功后，遍历每个函数的入口块 entry
			Operation *terminator = entry.getTerminator(); // 拿到结束算子（func.return）
			Value streamArg = getStreamArg(&entry); // streamArg

			SmallVector<kw_rt::AllocOp> allocs;
			for (Operation &op : entry.getOperations()) { // 遍历块内的所有算子
				if (auto allocOp = llvm::dyn_cast<kw_rt::AllocOp>(&op))
					allocs.push_back(allocOp); // 把所有 AllocOp 算子收集到 allocs 中
			}

			OpBuilder builder(terminator); // 把构建器的插入点定在 terminator（func.return）之前
			for (auto it = allocs.rbegin(); it != allocs.rend(); ++it) { // 反向迭代器：从后往前遍历 allocs
				// 按“后申请先释放”的顺序把中间缓冲释放掉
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
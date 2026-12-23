#include "KernelWeave/Common/GemmDispatchPolicy.h"
#include "KernelWeave/Dialect/KW/KWOps.h"
#include "KernelWeave/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"

#include <string>
#include <cmath>
#include <utility>

namespace mlir::kw {
namespace {

struct PrepackWeightsPass
	: public PassWrapper<PrepackWeightsPass, OperationPass<ModuleOp>> {
	MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrepackWeightsPass)

	// 含 Option 成员的 PassWrapper 必须显式提供默认构造与拷贝构造，供 Pass::clone() 使用。
	PrepackWeightsPass() = default;
	PrepackWeightsPass(const PrepackWeightsPass &other) : PassWrapper(other) {}

	Option<int64_t> minWmmaWork{*this, "min-wmma-work",
		llvm::cl::desc("Minimum M*N*K work required to prepack FP16 NK weight to KN"),
		llvm::cl::init(::kw::GemmDispatchConfig{}.min_wmma_work)
	};

	Option<int64_t> smallTileDimLimit{*this, "small-tile-dim-limit",
		llvm::cl::desc("M/N threshold separating 64x64 and 128x128 WMMA tiles"),
		llvm::cl::init(::kw::GemmDispatchConfig{}.small_tile_dim_limit)
	};

	Option<std::string> gemmPolicy{*this, "gemm-policy",
		llvm::cl::desc("GEMM dispatch score policy: work, linear-util, or power-util"),
		llvm::cl::init(::kw::gemmPolicyName(::kw::GemmDispatchConfig{}.policy))
	};

	Option<double> gemmUtilAlpha{*this, "gemm-util-alpha",
		llvm::cl::desc("Exponent alpha for power-util GEMM policy (must be finite and >= 0)"),
		llvm::cl::init(::kw::GemmDispatchConfig{}.util_alpha)
	};

	StringRef getArgument() const final {
		return "kw-prepack-weights";
	}

	StringRef getDescription() const final {
		return "Rewrite qualifying FP16 NK weights to offline-transposed KN weights for WMMA";
	}

	void runOnOperation() override {
		ModuleOp module = getOperation(); // 当前待优化的整个计算图模块
		MLIRContext *ctx = &getContext(); // 用于后面创建新的类型，属性和操作

		::kw::GemmDispatchConfig cfg; // 本次优化使用的GEMM策略配置
		cfg.min_wmma_work = minWmmaWork;
		cfg.small_tile_dim_limit = smallTileDimLimit;

		// Fail-Fast 校验
		if (!::kw::parseGemmPolicy(gemmPolicy.c_str(), cfg.policy)) {
			module.emitError("unsupported gemm-policy '")
				<< gemmPolicy << "', expected work, linear-util, or power-util";
			signalPassFailure();
			return;
		}

		if (!std::isfinite(gemmUtilAlpha) || gemmUtilAlpha < 0.0) {
			module.emitError("gemm-util-alpha must be a finite non-negative number, got ")
				<< gemmUtilAlpha;
			signalPassFailure();
			return;
		}
		cfg.util_alpha = gemmUtilAlpha;

		// 1. 建立模块顶层权重查找表
		llvm::DenseMap<StringRef, WeightOp> weightByName; 
		llvm::StringSet<> usedSymbols; // 记录所有已经占用的符号名称，目的是为了后续创建新符号时防止命名冲突
		for (Operation &topOp : module.getBody()->getOperations()) { // 遍历顶层所有的 Operation
			if (auto symOp = llvm::dyn_cast<SymbolOpInterface>(&topOp)) 
				usedSymbols.insert(symOp.getName());
			if (auto wOp = llvm::dyn_cast<WeightOp>(&topOp))
				weightByName[wOp.getSymName()] = wOp; // 遍历完毕后，这里保存了对应的IR操作，后续可以按名读取属性
		}

		// 辅助函数：生成模块内唯一的新符号名（优先 <orig>_kn，冲突时追加序号）。
		auto makeUniquePackedName = [&](StringRef origName) -> std::string {
			std::string base = (origName + "_kn").str();
			if (!usedSymbols.contains(base)) {
				usedSymbols.insert(base);
				return base;
			}
			for (int suffix = 1; ; ++suffix) {
				std::string cand = base + "_" + std::to_string(suffix);
				if (!usedSymbols.contains(cand)) {
					usedSymbols.insert(cand);
					return cand;
				}
			}
		};

		// 2. 收集全部 MatMulOp，目的是将遍历计算图与修改计算图两个过程分开，减少遍历过程中 IR 结构变化带来的处理难度
		SmallVector<MatMulOp> matmuls;
		module.walk([&](MatMulOp op) { // 递归进入 module 内部，包括函数体
			matmuls.push_back(op); // 只有找到 MatMul 时才会执行这个操作
		});

		// 在整个 Module 内，同一份原 kw.weight 若被多个达标 MatMul 消费，复用同一个 @w_kn 顶层符号，不重复打包
		llvm::DenseMap<Operation *, WeightOp> packedWeightMap;
		// 在同一 Block 内，多个达标 MatMul 消费同一 @w_kn 时，复用同一条 kw.get_weight @w_kn
		llvm::DenseMap<std::pair<Block *, Operation *>, GetWeightOp> blockGetWeightCache; 
		// 记录被改写过的旧 kw.get_weight，改写全部结束后清理已无剩余使用者的死节点
		llvm::SmallPtrSet<Operation *, 8> touchedGetWeights;

		// 逐个处理 MatMul
		for (MatMulOp matmulOp : matmuls) {
			// 仅自动优化 candidate == "auto" 的节点；用户显式指定 candidate="tiled" 时尊重手工设置。
			if (matmulOp.getCandidate() != "auto")
				continue;
			if (!matmulOp.getTransposeB())
				continue;

			// 仅对来自顶层静态权重的 RHS 做编译期预打包；激活张量不在编译期可知。
			// kw.matmul -> kw.get_weight @w1
			auto origGetWeight = matmulOp.getRhs().getDefiningOp<GetWeightOp>();
			if (!origGetWeight)
				continue;

			// "w1" -> kw.weight @w1 : tensor<256x128xf16>
			auto weightIt = weightByName.find(origGetWeight.getWeight()); // 按名查找对应的顶层权重声明
			if (weightIt == weightByName.end())
				continue;
			WeightOp origWeight = weightIt->second;

			// 仅重排原始未变换的 2D FP16 NK 权重。
			if (origWeight.getLayout() != "NK" || origWeight.getTransform() != "none")
				continue;
			auto weightTy = llvm::dyn_cast<RankedTensorType>(origWeight.getValueType());
			if (!weightTy || weightTy.getRank() != 2 || !weightTy.getElementType().isF16())
				continue;

			// 提取 inputDtype M N K
			auto lhsTy = llvm::cast<RankedTensorType>(matmulOp.getLhs().getType());// M K
			auto resTy = llvm::cast<RankedTensorType>(matmulOp.getResult().getType());// N K
			const KwDType inputDtype = lhsTy.getElementType().isF16() ? KW_F16 : KW_F32;
			const int64_t M = resTy.getDimSize(0);
			const int64_t N = resTy.getDimSize(1);
			const int64_t K = lhsTy.getDimSize(1);

			// 调用公共分发策略：只有重排成 KN 后确实能进 WMMA（如 >= min_wmma_work），才值得预打包。
			if (!::kw::shouldPrepackWeight(inputDtype, /*transpose_b=*/true, M, N, K, cfg))
				continue;

			// 3. 创建或复用顶层 KN 权重声明 @<name>_kn : tensor<K x N x f16>
			WeightOp packedWeight;
			auto packedIt = packedWeightMap.find(origWeight.getOperation());
			if (packedIt != packedWeightMap.end()) {
				packedWeight = packedIt->second;
			} else {
				std::string newName = makeUniquePackedName(origWeight.getSymName());
				// 关键细节：若原权重省略了 source 属性，getSource() 为空，必须回退为原符号名，
				// 确保 kwc.py 离线打包时依然读取原始 <orig_name>.bin 而非不存在的 <orig_name>_kn.bin。
				StringRef origSource = origWeight.getSource().empty()
					? origWeight.getSymName()
					: origWeight.getSource();
				auto packedTy = RankedTensorType::get({K, N}, weightTy.getElementType()); // 创建新的权重类型

				OpBuilder topBuilder(ctx); // MLIR 用于创建并插入 Operation 的工具
				topBuilder.setInsertionPointAfter(origWeight); // 指定插入位置
				packedWeight = topBuilder.create<WeightOp>(
					origWeight.getLoc(), newName, packedTy, "KN", origSource, "transpose_2d");
				packedWeightMap[origWeight.getOperation()] = packedWeight; // 登记对应关系
			}

			// 4. 在当前 Block 内创建或复用 kw.get_weight @<name>_kn : tensor<>（插在原 get_weight 后保证支配关系）
			Block *block = matmulOp->getBlock();
			// <当前 matmul 所在的 block，预打包权重 @ws_kn 对应的 Operation*>
			// 这么做的目的是在 Block 范围内复用 GetWeightOp
			std::pair<Block *, Operation *> cacheKey{block, packedWeight.getOperation()};
			GetWeightOp newGetWeight;
			auto getIt = blockGetWeightCache.find(cacheKey);
			if (getIt != blockGetWeightCache.end()) {
				newGetWeight = getIt->second;
			} else {
				OpBuilder fnBuilder(ctx);
				if (origGetWeight->getBlock() == block) {
					fnBuilder.setInsertionPointAfter(origGetWeight); // 插在原来的 get_weight 后面，遵循 SSA
				} else {
					fnBuilder.setInsertionPointToStart(block);
				}
				newGetWeight = fnBuilder.create<GetWeightOp>(
					origGetWeight.getLoc(),
					packedWeight.getValueType(), // 新操作产生的 SSA 值类型
					FlatSymbolRefAttr::get(ctx, packedWeight.getSymName())); // 创建指向 @ws_kn 的符号引用属性
				blockGetWeightCache[cacheKey] = newGetWeight; // 记录缓存
			}

			// 5. 仅局部改写当前达标 matmul 的 rhs 操作数与 transpose_b 属性，绝不全局替换原 %w
			matmulOp.getRhsMutable().assign(newGetWeight.getResult()); // 替换当前 matmul 的 rhs
			matmulOp.setTransposeB(false); // 修改转置属性，改为 false
			touchedGetWeights.insert(origGetWeight.getOperation()); // 登记可能失效的旧操作（用于判断是否可以进行死代码消除）
		}

		// 6. 清理已无剩余使用者的旧 kw.get_weight，使紧随其后的 --symbol-dce 能彻底删除废弃的原 kw.weight。
		for (Operation *oldGet : touchedGetWeights) {
			if (oldGet->use_empty())
				// 注意，这里仅删除了产生 SSA 值的操作，而没有删除模块顶层的声明，因此还需后续的 --canonicalize --symbol-dce
				oldGet->erase(); 
		}
	}
};

} // namespace

void registerPrepackWeightsPass() {
	PassRegistration<PrepackWeightsPass>();
}

} // namespace mlir::kw
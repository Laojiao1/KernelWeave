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

	StringRef getArgument() const final {
		return "kw-prepack-weights";
	}

	StringRef getDescription() const final {
		return "Rewrite qualifying FP16 NK weights to offline-transposed KN weights for WMMA";
	}

	void runOnOperation() override {
		ModuleOp module = getOperation();
		MLIRContext *ctx = &getContext();

		::kw::GemmDispatchConfig cfg;
		cfg.min_wmma_work = minWmmaWork;
		cfg.small_tile_dim_limit = smallTileDimLimit;

		// 1. 预扫描顶层符号，建立 O(1) 权重查找表并记录全部已占用符号名（避免冲突，也避免 SymbolTable::insert 所有权断言）
		llvm::DenseMap<StringRef, WeightOp> weightByName;
		llvm::StringSet<> usedSymbols;
		for (Operation &topOp : module.getBody()->getOperations()) {
			if (auto symOp = llvm::dyn_cast<SymbolOpInterface>(&topOp))
				usedSymbols.insert(symOp.getName());
			if (auto wOp = llvm::dyn_cast<WeightOp>(&topOp))
				weightByName[wOp.getSymName()] = wOp;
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

		// 2. 先收集全部 MatMulOp，避免边遍历边改写触发迭代器失效。
		SmallVector<MatMulOp> matmuls;
		module.walk([&](MatMulOp op) {
			matmuls.push_back(op);
		});

		// 同一份原 kw.weight 若被多个达标 MatMul 消费，复用同一个 @w_kn 顶层符号，不重复打包。
		llvm::DenseMap<Operation *, WeightOp> packedWeightMap;
		// 在同一 Block 内，多个达标 MatMul 消费同一 @w_kn 时，复用同一条 kw.get_weight @w_kn。
		llvm::DenseMap<std::pair<Block *, Operation *>, GetWeightOp> blockGetWeightCache;
		// 记录被改写过的旧 kw.get_weight，改写全部结束后清理已无剩余使用者的死节点。
		llvm::SmallPtrSet<Operation *, 8> touchedGetWeights;

		for (MatMulOp matmulOp : matmuls) {
			// 仅自动优化 candidate == "auto" 的节点；用户显式指定 candidate="tiled" 时尊重手工设置。
			if (matmulOp.getCandidate() != "auto")
				continue;
			if (!matmulOp.getTransposeB())
				continue;

			// 仅对来自顶层静态权重的 RHS 做编译期预打包；激活张量不在编译期可知。
			auto origGetWeight = matmulOp.getRhs().getDefiningOp<GetWeightOp>();
			if (!origGetWeight)
				continue;

			auto weightIt = weightByName.find(origGetWeight.getWeight());
			if (weightIt == weightByName.end())
				continue;
			WeightOp origWeight = weightIt->second;

			// 仅重排原始未变换的 2D FP16 NK 权重。
			if (origWeight.getLayout() != "NK" || origWeight.getTransform() != "none")
				continue;
			auto weightTy = llvm::dyn_cast<RankedTensorType>(origWeight.getValueType());
			if (!weightTy || weightTy.getRank() != 2 || !weightTy.getElementType().isF16())
				continue;

			auto lhsTy = llvm::cast<RankedTensorType>(matmulOp.getLhs().getType());
			auto resTy = llvm::cast<RankedTensorType>(matmulOp.getResult().getType());
			const KwDType inputDtype = lhsTy.getElementType().isF16() ? KW_F16 : KW_F32;
			const int64_t M = resTy.getDimSize(0);
			const int64_t N = resTy.getDimSize(1);
			const int64_t K = lhsTy.getDimSize(1);

			// 复用公共分发策略：只有重排成 KN 后确实能进 WMMA（如 >= min_wmma_work），才值得预打包。
			if (!::kw::shouldPrepackWeight(inputDtype, /*transpose_b=*/true, M, N, K, cfg))
				continue;

			// 3. 创建或复用顶层 KN 权重声明 @<name>_kn : tensor<K x N x f16>。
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
				auto packedTy = RankedTensorType::get({K, N}, weightTy.getElementType());

				OpBuilder topBuilder(ctx);
				topBuilder.setInsertionPointAfter(origWeight);
				packedWeight = topBuilder.create<WeightOp>(
					origWeight.getLoc(), newName, packedTy, "KN", origSource, "transpose_2d");
				packedWeightMap[origWeight.getOperation()] = packedWeight;
			}

			// 4. 在当前 Block 内创建或复用 kw.get_weight @<name>_kn（插在原 get_weight 后保证支配关系）。
			Block *block = matmulOp->getBlock();
			std::pair<Block *, Operation *> cacheKey{block, packedWeight.getOperation()};
			GetWeightOp newGetWeight;
			auto getIt = blockGetWeightCache.find(cacheKey);
			if (getIt != blockGetWeightCache.end()) {
				newGetWeight = getIt->second;
			} else {
				OpBuilder fnBuilder(ctx);
				if (origGetWeight->getBlock() == block) {
					fnBuilder.setInsertionPointAfter(origGetWeight);
				} else {
					fnBuilder.setInsertionPointToStart(block);
				}
				newGetWeight = fnBuilder.create<GetWeightOp>(
					origGetWeight.getLoc(),
					packedWeight.getValueType(),
					FlatSymbolRefAttr::get(ctx, packedWeight.getSymName()));
				blockGetWeightCache[cacheKey] = newGetWeight;
			}

			// 5. 仅局部改写当前达标 matmul 的 rhs 操作数与 transpose_b 属性，绝不全局替换原 %w。
			matmulOp.getRhsMutable().assign(newGetWeight.getResult());
			matmulOp.setTransposeB(false);
			touchedGetWeights.insert(origGetWeight.getOperation());
		}

		// 6. 清理已无剩余使用者的旧 kw.get_weight，使紧随其后的 --symbol-dce 能彻底删除废弃的原 kw.weight。
		for (Operation *oldGet : touchedGetWeights) {
			if (oldGet->use_empty())
				oldGet->erase();
		}
	}
};

} // namespace

void registerPrepackWeightsPass() {
	PassRegistration<PrepackWeightsPass>();
}

} // namespace mlir::kw
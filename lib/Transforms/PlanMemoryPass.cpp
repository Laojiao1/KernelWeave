#include "KernelWeave/Dialect/KWRT/KWRTDialect.h"
#include "KernelWeave/Dialect/KWRT/KWRTOps.h"
#include "KernelWeave/Dialect/KWRT/KWRTTypes.h"
#include "KernelWeave/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstdint>
#include <string>

namespace mlir::kw {
namespace {

constexpr int64_t kWorkspaceAlignBytes = 256;

static int64_t alignUp(int64_t value, int64_t alignment) {
	return ((value + alignment - 1) / alignment) * alignment;
}

static int64_t computeAlignedBufferBytes(RankedTensorType tensorTy) {
	const int64_t elemBytes = tensorTy.getElementType().isF16() ? 2 : 4;
	return alignUp(tensorTy.getNumElements() * elemBytes, kWorkspaceAlignBytes);
}

// 阶段 1 与阶段 2 之间的纯数据契约：不依赖任何 MLIR 对象，便于独立替换分配算法。
struct BufferLifetime {
	int64_t sizeBytes = 0;
	int64_t birth = 0;
	int64_t death = 0;
};

struct PlanResult {
	SmallVector<int64_t> offsets;
	int64_t totalWorkspaceBytes = 0;
};

struct FreeBlock {
	int64_t offset = 0;
	int64_t size = 0;
};

struct ActiveAlloc {
	int64_t offset = 0;
	int64_t size = 0;
	int64_t death = 0;
};

// 阶段 1：收集 alloc/dealloc 并构建 reshape_view 根缓冲别名组，
// 基于根缓冲与全部派生视图的真实最后使用者计算联合闭区间 [birth, death]。
// 全程不硬编码具体计算算子名，新算子只要遵守 DPS 与显式 alloc 约定即可直接复用。
static LogicalResult analyzeBufferLifetimes(func::FuncOp funcOp,
	Value &wsArg,
	SmallVectorImpl<kw_rt::AllocOp> &allocOps,
	SmallVectorImpl<kw_rt::DeallocOp> &deallocOps,
	SmallVectorImpl<BufferLifetime> &lifetimes) {
	// 当前算法用单基本块内的 Operation 顺序表示时间，先拦住多基本块控制流。
	if (funcOp.getBody().getBlocks().size() != 1)
		return funcOp.emitOpError("kw-plan-memory requires a single-block function");

	Block &entry = funcOp.getBody().front();
	if (entry.getNumArguments() < 3 ||
		!llvm::isa<kw_rt::WorkspaceType>(entry.getArgument(entry.getNumArguments() - 2).getType())) {
		return funcOp.emitOpError("expected !kw_rt.workspace argument at position N-2");
	}
	wsArg = entry.getArgument(entry.getNumArguments() - 2);

	llvm::DenseMap<Operation *, int64_t> opIndex;
	llvm::DenseMap<Value, size_t> allocToIndex;
	// 仅记录由 kw_rt.reshape_view 产生的别名值到其底层根缓冲的映射；外部参数/权重视图不入 allocOps。
	llvm::DenseMap<Value, Value> rootBuffer;
	SmallVector<SmallVector<Value>> aliasGroups;

	int64_t idx = 0;
	for (Operation &op : entry.getOperations()) {
		if (op.getNumRegions() > 0)
			return op.emitOpError("nested regions are not supported by kw-plan-memory");
		opIndex[&op] = idx++;

		if (auto allocOp = llvm::dyn_cast<kw_rt::AllocOp>(&op)) {
			size_t allocIdx = allocOps.size();
			Value res = allocOp.getResult();
			allocOps.push_back(allocOp);
			allocToIndex[res] = allocIdx;
			aliasGroups.push_back(SmallVector<Value>{res});
		} else if (auto deallocOp = llvm::dyn_cast<kw_rt::DeallocOp>(&op)) {
			deallocOps.push_back(deallocOp);
		} else if (auto viewOp = llvm::dyn_cast<kw_rt::ReshapeViewOp>(&op)) {
			Value src = viewOp.getInput();
			// SSA 拓扑序保证 src 的定义先于 viewOp，直接查表即可 O(1) 折叠任意深度视图链。
			Value root = rootBuffer.lookup(src);
			if (!root)
				root = src;
			Value viewRes = viewOp.getResult();
			rootBuffer[viewRes] = root;
			auto allocIt = allocToIndex.find(root);
			if (allocIt != allocToIndex.end())
				aliasGroups[allocIt->second].push_back(viewRes);
		}
	}

	// 护栏：禁止对派生别名执行 dealloc，避免双重释放或误释放非根缓冲句柄。
	for (kw_rt::DeallocOp deallocOp : deallocOps) {
		if (deallocOp.getBuffer().getDefiningOp<kw_rt::ReshapeViewOp>())
			return deallocOp.emitOpError("cannot dealloc a reshape_view alias directly");
	}

	lifetimes.reserve(allocOps.size());
	for (size_t allocIdx = 0; allocIdx < allocOps.size(); ++allocIdx) {
		kw_rt::AllocOp allocOp = allocOps[allocIdx];
		RankedTensorType tensorTy = allocOp.getResult().getType().getTensorType();
		if (!tensorTy || !tensorTy.hasStaticShape())
			return allocOp.emitOpError("allocated buffer must have a static shape");
		for (int64_t dim : tensorTy.getShape()) {
			if (dim <= 0)
				return allocOp.emitOpError("allocated buffer must have static positive dimensions");
		}
		if (!tensorTy.getElementType().isF32() && !tensorTy.getElementType().isF16())
			return allocOp.emitOpError("allocated buffer only supports f32 or f16 element types");

		const int64_t birth = opIndex[allocOp.getOperation()];
		int64_t death = birth;

		// 遍历根缓冲及其全部 reshape_view 派生值，将所有传递消费者的位置并入同一活跃区间。
		for (Value aliasVal : aliasGroups[allocIdx]) {
			for (OpOperand &use : aliasVal.getUses()) {
				Operation *user = use.getOwner();
				if (llvm::isa<kw_rt::DeallocOp>(user)) {
					if (aliasVal != allocOp.getResult())
						return user->emitOpError("cannot dealloc a reshape_view alias directly");
					continue;
				}
				if (user->getBlock() != &entry)
					return allocOp.emitOpError("allocated buffer escapes entry block");
				// 错误仍挂在根 allocOp 上，保持与既有负例 test/kw-plan-memory-invalid.mlir 的诊断契约一致。
				if (llvm::isa<func::ReturnOp>(user))
					return allocOp.emitOpError("allocated buffer cannot be returned directly");
				// reshape_view 自身不读写显存，但顺手更新 death 可覆盖无下游消费者的悬挂视图。
				if (llvm::isa<kw_rt::ReshapeViewOp>(user)) {
					death = std::max(death, opIndex[user]);
					continue;
				}
				// 护栏：除 kw_rt.reshape_view 外，其他产出 !kw_rt.buffer 的消费者仍属未知别名，直接 Fail-Fast。
				for (Type resTy : user->getResultTypes()) {
					if (llvm::isa<kw_rt::BufferType>(resTy)) {
						return user->emitOpError(
							"buffer-producing consumer (potential alias/view) is not supported by kw-plan-memory");
					}
				}
				death = std::max(death, opIndex[user]);
			}
		}

		lifetimes.push_back(BufferLifetime{
			computeAlignedBufferBytes(tensorTy), birth, death
		});
	}

	return success();
}

// 阶段 2A：线性预分配（不做复用），用于 D -> E 控制变量单独量化消除动态 alloc/free 的收益。
static PlanResult planLinear(ArrayRef<BufferLifetime> lifetimes) {
	PlanResult result;
	result.offsets.reserve(lifetimes.size());
	int64_t cursor = 0;
	for (const BufferLifetime &buf : lifetimes) {
		result.offsets.push_back(cursor);
		cursor += buf.sizeBytes;
	}
	result.totalWorkspaceBytes = cursor;
	return result;
}

// 按地址升序归还空闲块，并与相邻前驱、后继区间合并，防止碎片化。
static void releaseToFreeList(SmallVectorImpl<FreeBlock> &freeList, int64_t offset, int64_t size) {
	if (size <= 0)
		return;
	size_t pos = 0;
	while (pos < freeList.size() && freeList[pos].offset < offset)
		++pos;
	freeList.insert(freeList.begin() + pos, FreeBlock{offset, size});

	// 先尝试与前驱合并（合并后下标保持在合并块上）
	if (pos > 0) {
		FreeBlock &prev = freeList[pos - 1];
		FreeBlock &cur = freeList[pos];
		if (prev.offset + prev.size == cur.offset) {
			prev.size += cur.size; // 合并大小
			freeList.erase(freeList.begin() + pos); // 删除后一条记录
			--pos;
		}
	}
	// 再尝试与后继合并
	if (pos + 1 < freeList.size()) {
		FreeBlock &cur = freeList[pos];
		FreeBlock &next = freeList[pos + 1];
		if (cur.offset + cur.size == next.offset) {
			cur.size += next.size;
			freeList.erase(freeList.begin() + pos + 1);
		}
	}
}

// 阶段 2B：按地址排序、支持空闲块切分与相邻合并的 First-Fit 复用规划。
static PlanResult planReuseFirstFit(ArrayRef<BufferLifetime> lifetimes) {
	PlanResult result;
	result.offsets.reserve(lifetimes.size());

	SmallVector<ActiveAlloc> active; // 记录缓冲占用情况，以及生命周期
	SmallVector<FreeBlock> freeList; // 记录哪些空间还能用
	int64_t highWaterMark = 0; // 记录整块 workspace 至少要覆盖到哪里

	for (const BufferLifetime &buf : lifetimes) { // buf 是本轮即将分配的新缓冲
		// 严格不重叠条件：只有 birth_new > death_old（即 a.death < buf.birth）才允许回收复用。
		size_t i = 0;
		while (i < active.size()) {
			if (active[i].death < buf.birth) {
				releaseToFreeList(freeList, active[i].offset, active[i].size); // 回收旧缓冲，并尝试相邻合并
				active.erase(active.begin() + i); // 从活跃数组中移除这项记录
			} else {
				++i; // 只有当前元素继续保留时，才递增
			}
		}

		// 回收完成后，开始为当前缓冲寻找地址：first-fit
		int64_t assignedOffset = -1;
		for (size_t f = 0; f < freeList.size(); ++f) {
			if (freeList[f].size >= buf.sizeBytes) {
				assignedOffset = freeList[f].offset;
				if (freeList[f].size == buf.sizeBytes) { // 大小刚好相等，直接整块取走
					freeList.erase(freeList.begin() + f);
				} else { // 空闲块更大，从低地址一端取走需要的部分，将剩余部分的起点向后移动，同时减少剩余容量
					freeList[f].offset += buf.sizeBytes;
					freeList[f].size -= buf.sizeBytes;
				}
				break;
			}
		}

		// 如果没找到空闲块
		if (assignedOffset < 0) {
			// 如果最后一块空间不够大，但恰好位于整个 workspace 最末尾，就只补上缺少的部分
			if (!freeList.empty() &&
				freeList.back().offset + freeList.back().size == highWaterMark) {
				assignedOffset = freeList.back().offset;
				freeList.pop_back();
				highWaterMark = assignedOffset + buf.sizeBytes;
			} else { // 从 highWaterMark 往后放，然后增加整个缓冲的大小
				assignedOffset = highWaterMark;
				highWaterMark += buf.sizeBytes;
			}
		}

		result.offsets.push_back(assignedOffset); // 记录 offsets
		active.push_back(ActiveAlloc{assignedOffset, buf.sizeBytes, buf.death}); // 更新新缓冲
	}

	result.totalWorkspaceBytes = highWaterMark;
	return result;
}

// 阶段 3：删除全部 kw_rt.dealloc，原地将 kw_rt.alloc 替换为 kw_rt.workspace_view，并写回容量属性。
static void rewriteFunctionWithWorkspace(func::FuncOp funcOp,
	Value wsArg,
	ArrayRef<kw_rt::AllocOp> allocOps,
	ArrayRef<kw_rt::DeallocOp> deallocOps,
	const PlanResult &plan) {
	// 先删除所有 dealloc，断开对原 alloc 结果的死引用。
	for (kw_rt::DeallocOp deallocOp : deallocOps)
		deallocOp.erase();

	for (size_t i = 0; i < allocOps.size(); ++i) {
		kw_rt::AllocOp allocOp = allocOps[i];
		OpBuilder builder(allocOp);
		auto viewOp = builder.create<kw_rt::WorkspaceViewOp>(
			allocOp.getLoc(), // 原 alloc 的位置信息
			allocOp.getResult().getType(), // 缓冲类型
			wsArg, // 作为整块 workspace 的基地址
			builder.getI64IntegerAttr(plan.offsets[i])); // 将 c++ 中的字节偏移转换成 MLIR 整数属性
		allocOp.getResult().replaceAllUsesWith(viewOp.getResult()); // 将新引用替换掉旧引用
		allocOp.erase();
	}

	OpBuilder attrBuilder(funcOp.getContext());
	funcOp->setAttr("kw.workspace_bytes", attrBuilder.getI64IntegerAttr(plan.totalWorkspaceBytes));
}

struct PlanMemoryPass : public PassWrapper<PlanMemoryPass, OperationPass<ModuleOp>> {
	MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PlanMemoryPass)

	// 含 Option 成员的 PassWrapper 必须显式提供默认构造与拷贝构造，供 Pass::clone() 使用。
	PlanMemoryPass() = default;
	PlanMemoryPass(const PlanMemoryPass &other) : PassWrapper(other) {}

	Option<std::string> mode{*this, "mode",
		llvm::cl::desc("Static memory planning mode: none, linear, or reuse"),
		llvm::cl::init("none")
	};

	StringRef getArgument() const final {
		return "kw-plan-memory";
	}

	StringRef getDescription() const final {
		return "Plan static workspace offsets for kw_rt.alloc ops using exact liveness intervals";
	}

	void getDependentDialects(DialectRegistry &registry) const override {
		registry.insert<kw_rt::KWRTDialect>();
	}

	void runOnOperation() override {
		ModuleOp module = getOperation();
		if (mode != "none" && mode != "linear" && mode != "reuse") {
			module.emitError("unsupported plan-memory mode '")
				<< mode << "', expected none, linear, or reuse";
			signalPassFailure();
			return;
		}
		if (mode == "none")
			return;

		for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
			if (funcOp.isExternal())
				continue;

			Value wsArg;
			SmallVector<kw_rt::AllocOp> allocOps;
			SmallVector<kw_rt::DeallocOp> deallocOps;
			SmallVector<BufferLifetime> lifetimes;
			if (failed(analyzeBufferLifetimes(funcOp, wsArg, allocOps, deallocOps, lifetimes))) {
				signalPassFailure();
				return;
			}

			PlanResult plan = (mode == "linear")
				? planLinear(lifetimes)
				: planReuseFirstFit(lifetimes);
			rewriteFunctionWithWorkspace(funcOp, wsArg, allocOps, deallocOps, plan);
		}
	}
};

} // namespace

void registerPlanMemoryPass() {
	PassRegistration<PlanMemoryPass>();
}

} // namespace mlir::kw
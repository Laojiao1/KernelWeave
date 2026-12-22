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

// 阶段 1：收集 alloc/dealloc 并基于实际最后一次 SSA 使用者计算闭区间 [birth, death]。
// 全程不硬编码具体计算算子名，新算子只要遵守 DPS 与显式 alloc 约定即可直接复用。
static LogicalResult analyzeBufferLifetimes(func::FuncOp funcOp, // 待分析的函数
	Value &wsArg,
	SmallVectorImpl<kw_rt::AllocOp> &allocOps,
	SmallVectorImpl<kw_rt::DeallocOp> &deallocOps,
	SmallVectorImpl<BufferLifetime> &lifetimes) {
	// 基本块检查：要求单基本块，因为当前的生命周期分析算法准备直接使用 IR 中的 Operation 顺序来表示时间
	if (funcOp.getBody().getBlocks().size() != 1)
		return funcOp.emitOpError("kw-plan-memory requires a single-block function");

	Block &entry = funcOp.getBody().front();
	// 获取 workspace 参数
	if (entry.getNumArguments() < 3 ||
		!llvm::isa<kw_rt::WorkspaceType>(entry.getArgument(entry.getNumArguments() - 2).getType())) {
		return funcOp.emitOpError("expected !kw_rt.workspace argument at position N-2");
	}
	wsArg = entry.getArgument(entry.getNumArguments() - 2);

	llvm::DenseMap<Operation *, int64_t> opIndex; // 哈希映射：operation -> 它在基本块中的位置，用于快速判断缓冲使用者的位置
	int64_t idx = 0;
	for (Operation &op : entry.getOperations()) {
		// 第一版仅支持扁平单基本块；遇到含嵌套 Region 的控制流直接 Fail-Fast。
		if (op.getNumRegions() > 0)
			return op.emitOpError("nested regions are not supported by kw-plan-memory");
		opIndex[&op] = idx++; // 对每条 Operation 编号
		if (auto allocOp = llvm::dyn_cast<kw_rt::AllocOp>(&op)) {
			allocOps.push_back(allocOp); // 收集所有 alloc
		} else if (auto deallocOp = llvm::dyn_cast<kw_rt::DeallocOp>(&op)) {
			deallocOps.push_back(deallocOp); // 收集所有 dealloc
		}
	} // 到这里，编译期已经直到需要规划哪几个缓冲，以及整个函数中每一个操作的位置

	lifetimes.reserve(allocOps.size());
	for (kw_rt::AllocOp allocOp : allocOps) {
		RankedTensorType tensorTy = allocOp.getResult().getType().getTensorType(); // 获取类型信息
		if (!tensorTy || !tensorTy.hasStaticShape())
			return allocOp.emitOpError("allocated buffer must have a static shape");
		for (int64_t dim : tensorTy.getShape()) {
			if (dim <= 0)
				return allocOp.emitOpError("allocated buffer must have static positive dimensions");
		}
		if (!tensorTy.getElementType().isF32() && !tensorTy.getElementType().isF16())
			return allocOp.emitOpError("allocated buffer only supports f32 or f16 element types");

		const int64_t birth = opIndex[allocOp.getOperation()]; // 根据之前的哈希表，找到对应的 opIndex，即为 birth
		int64_t death = birth; // 初始化 death，后续不断更新

		for (OpOperand &use : allocOp.getResult().getUses()) { // getUses() 返回 Operand 使用关系，每个 Operand 描述某个 Operation 的某个操作数位置对应当前 Value 的引用
			Operation *user = use.getOwner(); // 从具体的操作数位置找到拥有它的 Operation，后续可以通过 user 找到该使用者位于整个函数的位置
			// 不要把 V1/V2 插在 return 前的 kw_rt.dealloc 当作死亡时间，否则复用率归零
			if (llvm::isa<kw_rt::DeallocOp>(user))
				continue;
			if (user->getBlock() != &entry)
				return allocOp.emitOpError("allocated buffer escapes entry block");
			if (llvm::isa<func::ReturnOp>(user))
				return allocOp.emitOpError("allocated buffer cannot be returned directly");
			// 护栏：若消费者产出新的 !kw_rt.buffer，可能是未分析的 reshape/subview 别名视图，直接拒绝。
			for (Type resTy : user->getResultTypes()) {
				if (llvm::isa<kw_rt::BufferType>(resTy)) {
					return user->emitOpError(
						"buffer-producing consumer (potential alias/view) is not supported by kw-plan-memory");
				}
			}
			death = std::max(death, opIndex[user]);
		}

		// 保存缓冲大小与生命周期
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
# KernelWeave —— 基于 MLIR 的端到端静态推理图 AOT 编译器

KernelWeave 是一个基于 MLIR 18 C++ 构建的 **端到端静态推理图 AOT 编译器**。

## 1. 项目简介

`KernelWeave` 致力于打通“静态计算图优化 → 自定义 MLIR 多层降级 → 独立 AOT 产物（`model.so`）→ 真实 GPU 算子执行”的完整编译链，并围绕真实测量到的硬件约束做可归因的性能优化：

- 编译期权重布局重排：针对 `[N, K]` 存储的转置权重，在编译期离线重排为连续 `[K, N]` 字节并改写 IR 引用，使满足条件的 FP16 Linear 在运行期切回 WMMA Tensor Core 路径。
- 编译期与运行期共享分发策略：将 `min_wmma_work`、`small_tile_dim_limit` 等硬件阈值收口到统一配置头，编译器 Pass 与底层 CUDA Runtime 共用同一套选择规则，并支持命令行覆盖，不写死单卡特例。
- 编译期静态显存规划与 CUDA Graph 执行：基于 `kw_rt` 层精确活跃区间 `[birth, death]`（Op-agnostic 扫描 SSA 使用关系，支持空闲块切分与相邻合并）实现 `--kw-plan-memory=none|linear|reuse`；配合 8 参数 `abi_version: 2` C ABI 入口硬校验（空指针、容量、256B 对齐），清零逐轮动态 `cudaMallocAsync/cudaFreeAsync` 并解锁静态 CUDA Graph 回放。
- 脱离 Python 的 AOT 部署：通过自研 `kw` 图方言、`kw_rt` 运行时方言、`TypeConverter` 与统一 C ABI `KwTensorDesc`，将计算图编译为主机端动态库 `model.so` + 打包权重，链接独立的纯裸指针 CUDA 运行库 `libkernelweave_cuda_rt.so`（不依赖 PyTorch/ATen）。

在架构定位上，`KernelWeave` 按通用、可扩展的编译底座设计：前端通过统一图级规范解耦（已支持 `torch.fx`，V3.5 规划 ONNX），底层通过统一 C ABI 解耦（已增量接入 `SiLU` / `Mul` / `Add` / `SiLU_Mul` / `Online Softmax`，后续可扩展 `LayerNorm`、量化支持或替换底层运行库）。

## 2. 系统架构

整条编译链区分纵向三层顺序降级（`kw -> kw_rt -> LLVM`）与横向多候选 kernel 分发：

```text
[模型与权重入口]
  手写静态 .mlir（V1） / PyTorch torch.fx 导出（V2） / ONNX（规划）
        │  产出：model.mlir + weights.bin + weights.json
        ▼
[第 1 层：kw Graph Dialect（kw.*）—— 图级校验、布局优化、融合与分发]
  - kw.weight / kw.get_weight / kw.transpose / kw.matmul / kw.bias_add / kw.relu / kw.cast / kw.bias_relu
  - kw.silu / kw.mul / kw.add / kw.silu_mul / kw.softmax（V3.2 多分支与融合）
  - 复用 MLIR --canonicalize / --cse / --symbol-dce 与自定义图 Pass
        │  TypeConverter（tensor -> !kw_rt.buffer）+ 显式 alloc/dealloc 生命周期
        ▼
[第 2 层：kw_rt Runtime Dialect（kw_rt.*）—— 设备缓冲、静态显存规划与后端调用抽象]
  - !kw_rt.workspace / kw_rt.workspace_view / kw_rt.alloc / kw_rt.dealloc / kw_rt.get_weight
  - kw_rt.gemm / kw_rt.bias_add / kw_rt.relu / kw_rt.cast / kw_rt.bias_relu / kw_rt.silu / kw_rt.mul / kw_rt.add / kw_rt.silu_mul / kw_rt.softmax
  - --kw-plan-memory=none|linear|reuse（Op-agnostic 生命周期分析 + First-Fit 切分合并复用）
        │  ConversionTarget + applyFullConversion
        ▼
[第 3 层：LLVM Dialect → AOT 编译链接]
  - 栈上打包统一 C ABI KwTensorDesc，降级为 llvm.call @kw_rt_*，workspace_view 降为字节级 GEP
  - 生成 8 参数 @kw_model_forward（abi_version: 2）及 Workspace 入口硬校验（空指针/容量/256B 对齐）
  - mlir-translate → LLVM IR → 编译链接生成 model.so + weights.bin/json（含 workspace_bytes / dynamic_allocs）
        │
        ▼
[独立薄 CUDA Runtime：libkernelweave_cuda_rt.so（nvcc -arch=sm_120）]
  - 纯裸指针 + cudaStream_t + 外部预分配静态 Workspace（保留 mode=none 动态 alloc/free 兼容）
  - 路由至 WMMA 128x128 / WMMA 64x64 / v1 tiled fallback、SiLU/Mul/Add/SiLU_Mul 及脱离 ATen 的 Online Softmax / Block Softmax
        │
        ▼
[GPU 执行与验证]
  - 纯 C++ AOT Runner（kw-run，支持 --cuda-graph） / Python ctypes 零拷贝对拍与 nsys/cuobjdump 归因
```

## 3. 仓库结构

```text
KernelWeave/
├── CMakeLists.txt                   # MLIR 18 编译器构建（build/compiler，-fno-rtti）
├── runtime/CMakeLists.txt           # CUDA 12.8 运行库与单测构建（build/runtime，sm_120）
├── include/KernelWeave/
│   ├── Common/                      # 两边共用的纯 C/C++ 头：ABI.h、GemmDispatchPolicy.h
│   ├── Dialect/                     # kw / kw_rt 方言 ODS 与头文件
│   └── Transforms/                  # 自定义 Pass 注册接口
├── lib/
│   ├── Dialect/                     # kw / kw_rt 方言实现
│   ├── Transforms/                  # 图校验、分发、预打包、融合、静态显存规划与降级 Pass
│   └── Runtime/                     # libkernelweave_cuda_rt.so 与裸指针 CUDA kernels
├── frontend/                        # 轻量 torch.fx 前端导出器（export_fx.py）
├── tools/                           # kw-opt、kwc.py 离线编译驱动、纯 C++ kw-run 执行器、kw_py_runner.py Python ctypes 零拷贝执行器
├── examples/                        # 静态计算图样例（FP32/FP16 Linear 与两层 MLP）
├── test/                            # MLIR lit + FileCheck 回归测试
├── tests/
│   ├── runtime/                     # 独立纯 C++ GPU 运行库单测（test_cuda_rt）
│   └── e2e/                         # 端到端 AOT GPU 闭环对拍测试（test_v1_e2e / test_v2_fp16_e2e / test_v2_5_fx_e2e.py / test_v3_1_workspace_e2e.py / test_v3_2_multibranch_e2e.py）
├── scripts/                         # 环境隔离与一键构建验收脚本
└── experiments/                     # 立项预打包 A/B、V2.4 四组消融（01_v2_ablation/）与 V3.1 静态显存及 CUDA Graph 消融（02_v3_1_memory_plan_ablation/），results/ 不入库
```

## 4. 前置立项实验摘要（RTX 5060 `sm_120` 实测）

在写编译器代码前，先在 `experiments/00_weight_prepack_ab/` 对现有 FP16 GEMM 做了同轮、同 stream 的权重预打包 A/B 测试，并用 `nsys` 核实了真实启动的 CUDA kernel（原始 CSV 见 `experiments/00_weight_prepack_ab/results/prepack_ab.csv`）：

| 用例 | shape `(M, N, K)` | `nk` GEMM (ms) | `kn` 预打包 GEMM (ms) | 纯 GEMM 加速 | 完整 FP16 Linear 加速 | `nsys` 实证切换后的 kernel |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `tiny_64` | `64x64x64` | 0.0127 | 0.0118 | 1.07x | 1.00x | `gemm_v1_tiled`（未达 `1M` 阈值） |
| `mlp_small` | `128x256x128` | 0.0227 | 0.0124 | 1.83x | 1.58x | `wmma_64_aligned`（预期） |
| `odd_tail` | `131x259x137` | 0.0227 | 0.0195 | 1.17x | 1.12x | `gemm_tensor_core_small_kernel<false>` |
| `square_512` | `512x512x512` | 0.2546 | 0.0263 | 9.67x | 8.29x | `gemm_tensor_core_small_kernel<true>` |
| `decode_m16` | `16x4096x4096` | 1.0863 | 0.2276 | 4.77x | 4.70x | `wmma_64_general`（预期） |
| `square_2048` | `2048x2048x2048` | 15.3464 | 0.5608 | 27.37x | 26.69x | `gemm_tensor_core_kernel<true>` |

实测同时揭示了两层核心价值：
- 中大矩阵（`512^3`、`2048^3`、`decode`）：编译期权重预打包切回 WMMA 带来 4.5x～27x 核心算力收益，且 `< 1M` 的 `tiny_64` 不进 WMMA，应受 `min_wmma_work` 约束跳过打包。
- 中小矩阵（`mlp_small`、`odd_tail`、`square_512`）：`nsys` 显示纯 GPU kernel 耗时远低于 PyTorch 端到端耗时（例如 `square_512` 纯 GPU 约 `13.5~16.6 us`，端到端 `26.32 us`），AOT 去掉 Python/PyTorch 调度壳 + 融合减少 launch 次数具备明确优化空间。

## 5. 环境要求与当前可运行命令

开发与测试环境：
- OS：WSL2 Ubuntu 20.04（x86_64）
- 编译器侧：CMake 3.28.6、GCC/G++ 9.4.0、Ninja、LLVM/MLIR 18.1.8（`/usr/lib/llvm-18`）、`lit` + `FileCheck`
- 运行库侧：CUDA Toolkit 12.8（`nvcc -arch=sm_120`）、RTX 5060 Laptop GPU

一键执行全链路构建与 6 步自动化回归（MLIR 编译器构建 → 24/24 `lit` 测试 → CUDA 运行库与 `kw-run` 构建 → 19 组运行库单测 → FP32 & FP16 端到端 AOT 真卡对拍与种子稳定性校验 → 三层 IR 导出到本地 `ir_dumps/`）：

```bash
bash scripts/02_build_and_check.sh
```

独立命令行编译并加载 `model.so` 在 GPU 上运行：

```bash
# 从原始 NK 布局静态图出发，开启 --prepack、--fuse-bias-relu 与静态显存复用规划（reuse）
python3 tools/kwc.py examples/04_mlp_2layer_fp16_nk.mlir --prepack --fuse-bias-relu --plan-memory-mode=reuse --init-seed 42 --out-dir build/demo_mlp_fp16

# 零 Python / 零 MLIR 的纯 C++ 进程动态加载 model.so，启用 --cuda-graph 在 GPU 上执行与多轮统计计时
./build/runtime/kw-run --model-dir build/demo_mlp_fp16 --warmup 50 --iters 200 --rounds 7 --cuda-graph

# 运行 V2.4 四组控制变量消融（无 Profiling 独立计时）与 nsys / cuobjdump 硬件归因
python3 experiments/01_v2_ablation/run_ablation.py
bash experiments/01_v2_ablation/profile_nsys_ncu.sh

# 运行 V2.5 PyTorch torch.fx 前端导出 + Python ctypes 零拷贝双参考对拍（Conda triton 环境）
/home/laojiao/miniconda3/envs/triton/bin/python tests/e2e/test_v2_5_fx_e2e.py

# 运行 V3.1 静态显存规划、8 参数 ABI v2 入口硬校验、版本拦截与 CUDA Graph 真机 E2E
/home/laojiao/miniconda3/envs/triton/bin/python tests/e2e/test_v3_1_workspace_e2e.py

# 运行 V3.1 D/E/F/G 控制变量实验与 nsys 归因
python3 experiments/02_v3_1_memory_plan_ablation/run_memory_ablation.py
bash experiments/02_v3_1_memory_plan_ablation/profile_v3_1_nsys.sh

# 运行 V3.2 SwiGLU FFN + Residual 与 3 路 Softmax 真机 E2E 验证
/home/laojiao/miniconda3/envs/triton/bin/python tests/e2e/test_v3_2_multibranch_e2e.py
```

当前实测通过内容（RTX 5060 `sm_120`，截至 V3.2）：
- `build/compiler/bin/kw-opt`（`kw` / `kw_rt` 双层方言，含显式 `kw.cast`/`kw_rt.cast`、`!kw_rt.workspace`/`kw_rt.workspace_view`、`--kw-prepack-weights` 编译期权重预打包、`--kw-fuse-bias-relu` 与 `--kw-fuse-silu-mul` 独立融合、`--kw-plan-memory=none|linear|reuse` 三段解耦静态显存规划与共享策略分发）编译通过，`check-kw` 24/24 `lit` + `FileCheck` 测试全部通过。
- `build/runtime/libkernelweave_cuda_rt.so` 编译通过，`test_cuda_rt` 19/19 组独立 GPU 单测通过（覆盖 FP32 tiled、FP16 tiled、WMMA 64/128-tile aligned & general、输入未 16B 对齐回退 `tiled`、输出未 32B 对齐降级 `general`、`cast`、对齐/奇数尾块 `bias_relu`、FP32 `silu`/`mul`/`add`/`silu_mul` 融合逐位一致、3 路 FP32 Softmax 分支与平移 `+20.0` FP16 Softmax）。
- 端到端 AOT 闭环验证全部通过（`test_v1_e2e` 3/3 + `test_v2_fp16_e2e` 11/11 + `test_kwc_seed_stability` 通过；每组均经 `kwc.py` 编译产出 `model.so` + 256B 对齐 `weights.bin/json`，再拉起全新纯 C++ `kw-run` 进程在真卡运行，并与独立 CPU `double` 参考逐元素对拍）。
- `frontend/export_fx.py` + `tools/kw_py_runner.py` 端到端闭环通过：`fp16_mlp` 双参考对拍（严格精度对齐 `1.897e-6`、原生 `nn.Module` `4.808e-5`）且 Python `ctypes` 与纯 C++ `kw-run` 输出逐字节一致（`0.000e+00`）；奇数尾块混合决策 MLP（Ref1 `3.695e-6` / Ref2 `4.234e-5`）、FP32 自定义 MLP（`1.043e-7`）、无偏置 Linear、末层 `Linear+ReLU`（`alloc=1`）及 6 项前后端非法输入/算子拦截全通过。
- `test_v3_1_workspace_e2e.py` 全通过（16/16）：`fp16_mlp_128` 三模式（`none`/`linear`/`reuse`）`workspace_bytes` 为 `0 / 360448 / 262144`、`dynamic_allocs` 为 `4 / 0 / 0`，`linear`/`reuse` 与 `none` 以及 Python/C++ 均逐字节一致（`0.000e+00`）；`fp16_linear_nobias`（`ws=0, dyn_allocs=0`）允许 Graph 捕获；`mode=none`（`dyn_allocs=4`）被准入拦截；4 项 ABI v2 入口硬校验（空指针、容量不足、负数容量、未 256B 对齐）均返回 `KW_ERR_INVALID_ARG (1)`；双 Runner 均拒绝 `abi_version: 1`；CUDA Graph 经 `0xA5` 哨兵值覆写回放后与 eager `reuse` 逐字节一致。
- `test_v3_2_multibranch_e2e.py` 全通过（25/25，`PlanMemoryPass.cpp` / `VerifyGraphPass.cpp` / `PrepackWeightsPass.cpp` / `DispatchGemmPass.cpp` 均零改动复用）：`swiglu_ffn_res_128` 实测 `589824 -> 393216 B`（`33.33%` 压缩率），`linear`/`reuse`/`fused vs unfused`/`py_runner vs C++`/`cuda_graph vs eager` 均 `0.000e+00`，`reuse` vs `Ref1`/`Ref2` 最大误差 `4.768e-07` / `2.442e-04`，交换律融合 vs `Ref1` 最大误差 `1.191e-07`；3 路 `Linear -> Softmax`（`fp32_block_259` `1.397e-09`、`fp32_online_2048` `3.492e-10`、`fp16_block_1027` `9.537e-07`）均直写输出且 `cuda_graph`/Python/C++ 逐位一致；4 项前端负例全部被拦截。

### V2.4 四组控制变量消融实测摘要（关闭 Profiling，多轮中位数）

在纯 C++ `kw-run` 中使用同源原始权重（A 组 FP32；B/C/D 组由同一份 FP32 派生 FP16，Bias 保持 FP32），本地运行脚本后生成的原始 CSV 与硬件证据位于 `experiments/01_v2_ablation/results/`（已在 `.gitignore` 中忽略不入库）：

| 模型 | A（FP32 基线） | B（FP16 无预打包） | C（FP16 预打包） | D（FP16 预打包+融合） | 预打包收益 B→C | 融合收益 C→D | 整体收益 A→D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlp_small`（`128x128->256->64`） | 0.0550 ms | 0.0692 ms | 0.0628 ms | 0.0393 ms | 1.10x | 1.60x | 1.40x |
| `mlp_odd`（`37x131->259->67`） | 0.0505 ms | 0.0717 ms | 0.0760 ms | 0.0657 ms | 0.94x | 1.16x | 0.77x |
| `mlp_512`（`512x512->512->512`） | 0.5097 ms | 0.5135 ms | 0.0725 ms | 0.0635 ms | **7.08x** | **1.14x** | **8.03x** |
| `linear_2048`（`2048^3+Bias+ReLU`） | 15.2866 ms | 15.1300 ms | 0.7084 ms | 0.6685 ms | **21.36x** | **1.06x** | **22.87x** |

四点核心归因结论：
1. **编译期权重预打包有效**：`nsys` 实证中大矩阵由 `tiled_transpose_b` 切换至 WMMA（`mlp_512` 纯 GEMM `235.2 -> 13.42 us`，`linear_2048` 纯 GEMM `15.32 -> 0.534 ms`），带动整图分别提速 **7.08x** 与 **21.36x**。
2. **Bias-ReLU 融合有效**：全部 4 个模型 C vs D 真卡输出逐字节一致（`max_abs_err = 0.0`），每次前向减少 1 次 Kernel 启动与 1 组 `cudaMallocAsync/cudaFreeAsync`（MLP `5->4`、`linear_2048` `2->1`），消除对应中间张量的逻辑读写（`2 MiB` / `32 MiB`），中位延迟获得 **1.06x～1.60x** 加速。
3. **成本模型改进方向**：`mlp_odd` 第 1 层（`37x259x131`）切至 `wmma_64<false>` 后单层中位耗时反由 `6.53 us` 增至 `7.01 us`（`64x64x32` tile 有效覆盖率约 `38.3%` 且寄存器更高），表明单一 `M×N×K` 阈值不足以精准预测非整除矩阵的 WMMA 收益，已列入 V3 成本模型改进方向。
4. **小模型存在明显非计算执行开销**：`nsys` 同一时间线统计显示，D 组小模型在 GPU 计算 Kernel 之间存在显著间隔（`mlp_small` 81.2%、`mlp_512` 32.9%、`linear_2048` 仅 1.0%），且关联分析表明后续 CPU `cudaLaunchKernel` 均在前一 Kernel 结束前即已返回；后续已在 V3.1 中通过静态显存规划与 CUDA Graph 完整验证并消除该开销。

### V3.1 静态显存规划与 CUDA Graph 控制变量实测摘要（D/E/F/G）

在全部开启 `--prepack --fuse-bias-relu` 的前提下，单变量对比 D（`none` 动态分配）、E（`linear` 线性预分配 Workspace）、F（`reuse` 活跃区间复用 Workspace）与 G（`reuse` + `--cuda-graph`），原始 CSV 与 `nsys` 摘要位于 `experiments/02_v3_1_memory_plan_ablation/results/`（本地生成不入库）。全部模型 E/F/G 与 D 组输出均 `max_abs_err = 0.0`（逐字节一致）：

| 模型 | D `none` (us) | E `linear` (us) | F `reuse` (us) | G `reuse+graph` (us) | Workspace 压缩率 (E→F) | 进程 GPU 显存 (E→F) | vs D (G) | F→G |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlp_small` | 59.4 | 67.9 | 78.9 | 11.9 | 27.27% (`360448 -> 262144 B`) | 1206.6 → 1206.6 MiB | **4.99x** | **6.63x** |
| `mlp_odd` | 59.2 | 58.6 | 61.9 | 29.4 | 27.54% (`105984 -> 76800 B`) | 1206.6 → 1206.6 MiB | **2.01x** | **2.11x** |
| `mlp_512` | 64.6 | 58.9 | 55.1 | 37.4 | 42.86% (`3670016 -> 2097152 B`) | 1212.6 → 1210.6 MiB | **1.73x** | **1.47x** |
| `linear_2048` | 652.9 | 639.0 | 624.7 | 640.0 | 0.00% (`16777216 B`) | 1254.6 → 1254.6 MiB | 1.02x | 0.98x |

三点核心 `nsys` 归因结论（严守证据边界）：
1. **小模型主要可观测收益来自 Graph 提交方式**：D→E 证实动态 `cudaMallocAsync/cudaFreeAsync` 可从 `124/124` 清零（单次中位仅 `0.28..0.40 us`），但 `mlp_small` 并未随之明显加速；F→G 复用同一份 `reuse` 包并切至 CUDA Graph 后，155 次逐核 `cudaLaunchKernel` 合并为 31 次整图 `cudaGraphLaunch`（中位 `6.17 us`），三个 MLP 的稳态中位数均明显下降且极差收敛（`mlp_small` `11.4..14.2 us`）。补采节点级时间线显示回放时相邻 Kernel 排布更紧，但当前对照组不足以进一步断言某条特定系统提交路径（如 WSL2 WDDM）是唯一根因。
2. **同口径节点时间线观测（不做跨组跨趟相减）**：`mlp_512` 的 D→E→F 延迟呈单调下降且 Workspace 压缩 `42.86%`（进程口径同步下降 `2.0 MiB`）。原图级 `nsys` 报告中 D/F 含首次与预热的 31 次平均 Kernel 之和为 `35.47 us` / `35.54 us`，G 组不含回放节点均值，不能与另一趟正式无 Profiling 实验的 `37.4 us` 中位数相减或视为理论下界；在补采 `mlp_512` G 组节点级时间线（20 次前向首尾跨度）上，相邻 Kernel 间隔共 `128291 ns`（约 `6.415 us`/次），Kernel 时间占首尾跨度 `700429 / 828720 ≈ 84.52%`（仅描述该选定追踪区间，不含首尾 Event 边界与 Kernel 内部利用率）。
3. **大矩阵算力主导与系统因果链**：`linear_2048` 单轮计算约 `630 us`、仅 2 个融合 Kernel，D/E/F/G 基本持平；但对中小模型，正是静态显存规划清零动态分配、固化显存地址拓扑，才解锁了安全可捕获的静态 CUDA Graph。

## 6. 开发进度与后续规划

- [x] 立项实验：FP16 权重预打包同轮 A/B 基准与 `nsys` 真实 kernel 核对
- [x] V1.1：双构建目录隔离、公共 `ABI.h` / `GemmDispatchPolicy.h`、空壳 `kw-opt` 与独立 CUDA Runtime GPU 单测
- [x] V1.2：第 1 层 `kw` 图方言（6 个结构化 Op）、图级合法性校验 Pass 与共享策略分发 Pass
- [x] V1.3：第 2 层 `kw_rt` 运行时方言、`TypeConverter`、显存生命周期插入与 LLVM Dialect 降级
- [x] V1.4：`kwc` AOT 编译驱动、`weights.bin/json` 打包与纯 C++ `kw-run` 独立加载执行闭环（FP32 单 Linear + 常规/奇数尾块两层 MLP 全通过）
- [x] V2.1：FP16 显式精度语义（`kw.cast`/`kw_rt.cast`）、WMMA 64/128-tile 移植与细粒度运行期对齐保护、FP16 NK/KN 端到端对拍通过
- [x] V2.2：编译期权重预打包优化 Pass（`--kw-prepack-weights`）、共享权重局部改写、阈值覆盖与同模型混合决策验证通过
- [x] V2.3：独立 Bias-ReLU 算子融合 Pass（`--kw-fuse-bias-relu`）、`kw.bias_relu`/`kw_rt.bias_relu`、融合 CUDA Kernel 与真卡逐位一致对拍通过
- [x] V2.4：A/B/C/D 四组控制变量消融实验（无 Profiling 多轮中位数）与 `nsys`/`cuobjdump` 硬件归因完成
- [x] V2.5：轻量 `torch.fx` 前端导出与 Python `ctypes` 零拷贝双参考对拍全通过（双参考 + Python/C++ 逐字节交叉对拍 + 6 项负例保护）
- [x] V3.1：三段解耦静态显存规划 Pass（`--kw-plan-memory=none|linear|reuse`）、8 参数 Workspace C ABI（`abi_version: 2`）、`kw-run --cuda-graph`（含 `0xA5` 哨兵值真实回放校验）与 D/E/F/G 控制变量 `nsys` 归因完成
- [x] V3.2：增量接入 `silu`/`mul`/`add`/`silu_mul` 融合与脱离 ATen 的 `Online Softmax`，验证 `SwiGLU FFN + Residual`（`PlanMemoryPass` 零改动复用，`589824 -> 393216 B`）与 3 路 `Linear -> Softmax` 多分支 DAG
- [ ] V3.3：三策略 GEMM 成本模型实验（含 `decode_m1` 与非整除 `N`/`K` 独立验证集）+ `BiasReLUCast` 融合
- [ ] V3.4：V3 全链路消融及 `cuBLAS / cuBLASLt`、`PyTorch Eager` 外部基线对标
- [ ] V3.5：抽离共享 `frontend/kw_builder.py`、收口版 `frontend/export_onnx.py` 与 FX/ONNX 双前端交叉验收
- [ ] V3.6（可选）：GEMM Epilogue 融合实验

当前状态：V1、V2（V2.1～V2.5）、V3.1（静态显存规划、8 参数 Workspace C ABI、`abi_version: 2`、CUDA Graph 与 D/E/F/G 硬件归因）与 V3.2（`silu`/`mul`/`add`/`silu_mul` 融合、`Online Softmax`、`SwiGLU FFN + Residual` 与 3 路 `Linear -> Softmax`）均已在 RTX 5060 `sm_120` 上完成并通过验证；等待 V3.2 复盘后进入 V3.3（三策略 GEMM 成本模型与 `BiasReLUCast`）。

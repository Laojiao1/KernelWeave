# KernelWeave

> **V3 已完成 · V3.5**　支持从 PyTorch FX 和 ONNX 导入静态计算图，编译为可由独立 C++ 进程运行的模型包。

KernelWeave 是面向 NVIDIA GPU 的静态推理图 AOT 编译器，基于 C++、MLIR 和 CUDA 实现。它在编译期决定哪些算子可以融合、权重如何布局、每层 GEMM 选用哪个 CUDA Kernel，以及哪些中间张量可以复用同一段显存。

已验证两层 MLP、带残差连接的 SwiGLU FFN 和 Linear + Softmax 等模型。C++ 推理依赖 KernelWeave CUDA 运行库和 CUDA 环境，无需 Python、PyTorch、ONNX Runtime 或 MLIR 工具链。

## 项目架构

```mermaid
flowchart TB
    subgraph frontend["前端 · 静态图导入"]
        PT["PyTorch nn.Module"] -->|torch.fx| FX["FX 前端"]
        ONNX["ONNX 模型 · opset 17"] --> OX["ONNX 前端"]
        FX --> BUILDER["共享 KwIRBuilder<br/>生成 model.mlir 与原始权重"]
        OX --> BUILDER
    end

    subgraph compile["编译期 · kwc.py / kw-opt"]
        KW["kw 图方言<br/>图校验 · 权重预打包 · 算子融合 · GEMM 分发"]
        KW --> RT["kw_rt 运行时方言<br/>缓冲区生命周期分析 · Workspace 规划"]
        RT --> LLVM["LLVM IR · 主机代码生成与链接"]
        KW -->|权重布局| BIN["weights.bin"]
        RT -->|张量与显存信息| META["weights.json"]
        LLVM --> SO["model.so"]
    end

    BUILDER -->|model.mlir| KW
    BUILDER -->|原始权重| BIN
    IR["手写 MLIR"] --> KW
    BIN --> PKG["AOT 模型包"]
    META --> PKG
    SO --> PKG

    subgraph runtime["运行时 · 模型加载与 GPU 执行"]
        CPP["C++ · kw-run"] --> FWD["kw_model_forward"]
        PY["Python · ctypes"] --> FWD
        FWD -->|C ABI| CUDA["KernelWeave CUDA Runtime"]
        CUDA --> GPU["NVIDIA GPU · CUDA Kernels"]
    end

    PKG --> CPP
    PKG --> PY
```

[编译驱动](tools/kwc.py) 将模型的主机端执行逻辑编译为 `model.so`，把预处理后的权重写入 `weights.bin`，并在 `weights.json` 中记录张量信息、权重偏移和 Workspace 容量。[C++ 执行器](tools/kw-run/kw-run.cpp) 加载模型包并准备显存，模型通过 C ABI 调用 [CUDA 运行库](lib/Runtime/) 中的算子。

## 已实现的核心能力

- **FX 与 ONNX 双前端**　[FX 前端](frontend/export_fx.py) 和 [ONNX 前端](frontend/export_onnx.py) 解析各自的计算图，通过[共享构建器](frontend/kw_builder.py) 生成同一套 `kw` 方言，复用后续的图优化、显存规划和代码生成流程。
- **自定义 MLIR 方言与多级降级**：用 `kw` 表达张量计算和多分支依赖，用 `kw_rt` 显式表达设备缓冲区、权重和 CUDA Stream，再降级到 LLVM。
- **混合精度与图融合**：显式表示 FP16/FP32 转换，支持 Bias + ReLU、Bias + ReLU + Cast、SiLU + Mul 融合。改写前检查精度和消费者数量，保留其他分支仍需使用的中间结果。
- **权重预打包与算子分发**：按矩阵形状和布局选择 Tiled 或 WMMA GEMM。预打包与分发共用[评分策略](include/KernelWeave/Common/GemmDispatchPolicy.h)，支持 `work`、`linear-util` 和 `power-util`。Softmax 支持 Online 与通用 Block 两条路径。
- **编译期显存规划**：[PlanMemoryPass](lib/Transforms/PlanMemoryPass.cpp) 根据 SSA 最后一次使用确定缓冲区生命周期，以 First-Fit 分配 256 字节对齐的地址，支持动态分配、线性预分配和生命周期复用。
- **独立部署与 GPU 执行**：C++ 执行器支持 CUDA Graph 捕获与回放。[Python 执行器](tools/kw_py_runner.py) 可通过 `ctypes` 直接传入 PyTorch CUDA 张量的设备指针和流句柄。

## 双前端支持范围与验证

两个前端均面向固定形状的 FP16/FP32 推理图。ONNX 前端限定 opset 17，支持以下计算。

- 线性层支持二维 `MatMul` 和常量权重的 `Gemm`，可折叠二维常量转置。`Gemm` 支持 `transB=0/1`，要求 `transA=0`、`alpha=1`，若有偏置则须为一维常量且 `beta=1`。
- `Add` 支持一维常量偏置和同形状残差，`Mul` 支持同形状激活相乘。仅当 `Sigmoid(x)` 的结果只被用于乘以原输入且未作为图输出时，前端才将该模式识别为 SiLU。
- 还支持 `Relu`、FP16/FP32 之间的 `Cast` 和二维张量末维 `Softmax`。独立 Sigmoid、通用广播、运行期转置和同一权重同时按 KN、NK 两种布局使用均会被拒绝。

GEMM 在 FP32 中累加并写出结果，中间激活可继续保留 FP32。若源图明确要求把 FP16 结果转为 FP32，前端会在该分支先保留 FP16 舍入。模型出口默认沿用当前计算类型，也可通过两个导出函数的 `output_dtype` 指定 `"f16"` 或 `"f32"`。

[双前端端到端测试](tests/e2e/test_v3_5_dual_frontend_e2e.py) 使用同一份 PyTorch 模型、权重和输入，分别经 FX 和 ONNX 生成部署包。在 RTX 5060 Laptop GPU 上，七组模型的两条路径均得到逐字节一致的输出张量和打包权重。ONNX 路径相对 ONNX Runtime CPU 参考输出的最大绝对误差为 `2.440e-4`。显式舍入另用手算和 ONNX `ReferenceEvaluator` 校验。

以 SwiGLU 的门控分支为例，ONNX 导出器可以直接给出 `[128,256]` 的 KN 权重，也可以保留 `[256,128]` 的 NK 权重和一次转置。后一种情况下，前端将转置折叠到矩阵乘法的布局属性中，编译器再离线预打包。两个样例最终都使用 KN 权重和 384 KiB Workspace。

## 优化实测

以下结果来自 RTX 5060 Laptop GPU（`sm_120`）上的项目内部消融实验。每组只改变表中列出的条件，延迟取预热后 CUDA Event 测得的整图 GPU 延迟中位数。各项加速比不能相乘。

### 测试模型

表中的形状用 `[行数, 特征数]` 表示。两层 MLP 的计算顺序为 `Linear → ReLU → Linear`，箭头依次列出输入、隐藏层和输出的形状。

| 模型 | 张量形状 | 结构与测试目的 |
| --- | --- | --- |
| `linear_2048` | `[2048,2048] → [2048,2048]` | 单层 Linear 接 ReLU，观察大方阵 GEMM 的权重布局与 Tensor Core 收益。 |
| `mlp_small` | `[128,128] → [128,256] → [128,64]` | 小型两层 MLP，观察短 Kernel 的提交开销和 CUDA Graph 回放效果。 |
| `mlp_512` | `[512,512] → [512,512] → [512,512]` | 两层均为规整方阵，分别对比 GEMM 分发、算子融合和显存复用。 |
| `mlp_odd` | `[37,131] → [37,259] → [37,67]` | 维度不能整除计算块，验证尾块处理和两层选择不同 GEMM 实现的情况。 |
| `mlp_decode_m4` | `[4,1024] → [4,1025] → [4,67]` | 用 4 行输入模拟解码阶段的窄矩阵，验证首层分发决策对整图的影响。 |
| `mlp_2048` | `[2048,1024] → [2048,1024] → [2048,512]` | 隐藏层 FP32 激活占 8 MiB，测试融合后省去中间读写的收益。 |
| `swiglu_ffn_res_128` | `[128,128] → 两路 [128,256] → [128,128]` | SwiGLU 的门控分支与上投影分支相乘，下投影后加回原输入，验证多分支显存复用。 |
| `linear_softmax_2048` | `[32,512] → [32,2048]` | 无偏置 Linear 后沿最后一维执行 Softmax，观察窄矩阵与归一化的整图开销。 |
| `terminal_linear_relu_f16` | `[128,128] → [128,256]` | 单层 Linear 接 ReLU，验证融合算子能否直接写入外部 FP16 输出缓冲区。 |

### 推理延迟

| 优化 | 测试模型 | 对照条件 | 优化前 → 优化后 | 加速比 |
| --- | --- | --- | ---: | ---: |
| [权重预打包与 WMMA 分发](experiments/01_v2_ablation/run_ablation.py) | `linear_2048` | FP16，NK + Tiled → KN + WMMA | 15.1300 → 0.7084 ms | **21.36×** |
| 权重预打包与 WMMA 分发 | `mlp_512` | FP16，两层 GEMM 同时切换 | 513.5 → 72.5 μs | **7.08×** |
| Bias + ReLU 融合 | `mlp_512` | 固定预打包与 WMMA，开启融合 | 72.5 → 63.5 μs | 1.14× |
| [CUDA Graph 回放](experiments/02_v3_1_memory_plan_ablation/run_memory_ablation.py) | `mlp_small` | 固定显存复用，逐个提交算子 → 图回放 | 78.9 → 11.9 μs | **6.63×** |
| CUDA Graph 回放 | `mlp_512` | 固定显存复用，逐个提交算子 → 图回放 | 55.1 → 37.4 μs | 1.47× |
| [GEMM 策略选择](experiments/03_v3_3_gemm_cost_model/eval_gemm_policies.py) | `mlp_decode_m4` | 图回放，`linear-util` → `work` | 139.1 → 82.2 μs | **1.69×** |
| [Bias + ReLU + Cast 融合](experiments/03_v3_3_gemm_cost_model/eval_bias_relu_cast_ablation.py) | `mlp_2048` | 图回放，将独立 Cast 并入 Bias + ReLU | 265.5 → 248.7 μs | 1.07× |

### 显存规划与融合

| 模型 | 优化方式 | Workspace 容量 | 降幅 |
| --- | --- | ---: | ---: |
| `mlp_512` | 线性预分配 → 生命周期复用 | 3.5 → 2 MiB | **42.86%** |
| `mlp_odd` | 线性预分配 → 生命周期复用 | 103.5 → 75 KiB | 27.54% |
| [`swiglu_ffn_res_128`](tests/e2e/test_v3_2_multibranch_e2e.py) | 多分支图上的生命周期复用 | 576 → 384 KiB | 33.33% |
| `mlp_2048` | 在复用基础上融合 Bias + ReLU + Cast | 16 → 12 MiB | 25% |
| [`terminal_linear_relu_f16`](tests/e2e/test_v3_3_bias_relu_cast_e2e.py) | 融合后直接写入外部 FP16 输出缓冲区 | 256 → 128 KiB | **50%** |

## 外部基线对标

在同一张 RTX 5060 Laptop GPU 上，先比较相同输入、输出精度下的单次矩阵乘法，再用相同权重和输入运行完整模型。以下延迟均取预热后 CUDA Event 计时结果的中位数，单位为 μs。[实验档案](experiments/04_v3_4_external_baselines/archive/README.md) 包含复现命令、逐轮数据和 Nsight Systems 记录。

### 单算子与 cuBLAS、cuBLASLt 对比

输入和权重为 FP16，累加和输出为 FP32。各路径均使用 CUDA Graph 回放。cuBLAS 和 cuBLASLt 各测 KN、NK 两种权重布局，按每个形状的 10 轮中位数选出最快外部路径。cuBLASLt 只取默认启发式返回的一个候选，Workspace 上限为 32 MiB。

| 样本 | M × N × K | KernelWeave | 最快外部路径 | 外部延迟 | 吞吐量达成率 |
| --- | --- | ---: | --- | ---: | ---: |
| `mlp_small_l1` | 128 × 256 × 128 | 9.55 | cuBLAS NK | 9.01 | 94.4% |
| `mlp_odd_l1` | 37 × 259 × 131 | 9.99 | cuBLASLt NK | 8.71 | 87.2% |
| `mlp_512_l1` | 512 × 512 × 512 | 16.42 | cuBLASLt KN | 17.33 | 105.5% |
| `linear_2048` | 2048 × 2048 × 2048 | 551.92 | cuBLASLt NK | 504.27 | 91.4% |
| `decode_m1` | 1 × 4096 × 4096 | 230.88 | cuBLAS NK | 103.05 | 44.6% |
| `decode_m4` | 4 × 1025 × 1024 | 39.41 | cuBLASLt KN | 14.07 | 35.7% |
| `decode_m16` | 16 × 4096 × 4096 | 215.12 | cuBLASLt NK | 44.15 | 20.5% |

### 整图与 PyTorch 对比

KernelWeave 使用静态显存复用和 CUDA Graph，沿用 `work` 策略，关闭 Bias + ReLU + Cast 融合。PyTorch 原生模型的激活和输出为 FP16，KernelWeave 保留 FP32 中间计算和输出，按需插入 Cast。表中比较两套执行流程，精度转换的位置有所不同。

| 模型 | V2 配置 | KernelWeave 回放 | PyTorch Eager | PyTorch 回放 | 相对 Eager 加速比 | 相对 PyTorch 回放加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlp_small` | 42.75 | 12.80 | 38.19 | 11.31 | 2.98× | 0.88× |
| `mlp_odd` | 57.45 | 24.00 | 57.75 | 12.91 | 2.41× | 0.54× |
| `mlp_512` | 61.60 | 38.20 | 56.49 | 47.38 | 1.48× | **1.24×** |
| `linear_2048` | 680.25 | 638.05 | 522.30 | 515.30 | 0.82× | 0.81× |
| `swiglu_ffn_res` | 92.40 | 17.00 | 65.49 | 13.65 | **3.85×** | 0.80× |
| `linear_softmax_2048` | 33.15 | 25.75 | 23.13 | 14.51 | 0.90× | 0.56× |

## 快速上手

当前开发环境为 WSL2 Ubuntu、LLVM/MLIR 18、CUDA Toolkit 12.8、CMake 和 Ninja。[环境脚本](scripts/01_env.sh) 使用本地工具链路径，首次构建前请核对 `cmake_bin`、LLVM 和 CUDA 安装位置。[运行库](runtime/CMakeLists.txt) 当前面向 `sm_120` 构建。

在项目根目录执行以下命令，构建并测试编译器与运行库，然后编译运行[两层 FP16 MLP](examples/04_mlp_2layer_fp16_nk.mlir)。

```bash
# 1. 构建并运行 MLIR、CUDA Runtime 和 C++ 端到端测试
bash scripts/02_build_and_check.sh

# 2. 生成演示权重，编译模型并保存各阶段 IR
bash scripts/01_env.sh python3 tools/kwc.py examples/04_mlp_2layer_fp16_nk.mlir \
    --init-seed 42 --prepack --fuse-bias-relu --plan-memory-mode=reuse \
    --out-dir build/demo_mlp_fp16 --dump-ir-dir build/demo_mlp_fp16/ir

# 3. 用独立 C++ 进程运行模型，测量 CUDA Graph 回放延迟
./build/runtime/kw-run --model-dir build/demo_mlp_fp16 \
    --cuda-graph --warmup 50 --iters 200 --rounds 7
```

示例使用自动生成的输入。成功后可在 `[kw-run] PASS` 行查看 `plan=reuse`、`graph=1`、`ws=262144 B` 和延迟中位数。在 `build/demo_mlp_fp16/ir/` 下可对照 `*.kw.mlir` 中的 GEMM 候选与 `*.kw_rt.mlir` 中的缓冲区偏移。

### 从 PyTorch 或 ONNX 运行模型

完成上述构建后，在安装了 CUDA 版 PyTorch、NumPy、ONNX 和 ONNX Runtime 的 Python 环境中运行双前端测试。项目实测版本为 Python 3.10、PyTorch 2.11.0+cu128、NumPy 2.2.6、ONNX 和 ONNX Runtime 1.23.2。仅导入已有 ONNX 模型时，Python 侧只需 NumPy 和 ONNX。

```bash
# 在项目根目录运行，测试内部会调用隔离的编译环境
python tests/e2e/test_v3_5_dual_frontend_e2e.py
```

测试生成的模型、输入和参考输出位于 `build/e2e/v3_5_dual_frontend/`。下面用其中一个 SwiGLU 样例单独演示 ONNX 导入、AOT 编译和 C++ 回放。

```bash
sample=build/e2e/v3_5_dual_frontend/fp16_swiglu_folded_kn
demo=build/demo_onnx

python frontend/export_onnx.py "$sample/model.onnx" "$demo"
bash scripts/01_env.sh python3 tools/kwc.py "$demo/model.mlir" \
    --weights-dir "$demo/weights_raw" --prepack --fuse-silu-mul \
    --plan-memory-mode=reuse --out-dir "$demo/pkg" --dump-ir-dir "$demo/ir"

./build/runtime/kw-run --model-dir "$demo/pkg" --cuda-graph \
    --input "$sample/in.bin" --output "$demo/out.bin"
cmp "$demo/out.bin" "$sample/out_eager.bin"
```

`kw-run` 成功时应显示 `graph=1` 和 `ws=393216 B`。`cmp` 无输出且退出码为 0，表示回放结果与测试保存的普通前向输出逐字节一致。查看 `$sample/fx_out/model.mlir` 与 `$sample/onnx_out/model.mlir` 可对照两种前端的初始权重布局。部署时需确保动态链接器能找到 `libkernelweave_cuda_rt.so`，当前编译命令会把构建机的运行库目录写入模型的动态库搜索路径。

## 命令行参数

编译时用 `kwc.py` 选择图优化和显存规划方式，运行时用 `kw-run` 选择输入、执行方式与计时参数。要启用 CUDA Graph，编译时须选择 `linear` 或 `reuse`，并确保清单中的 `dynamic_allocs` 为 0。

<details>
<summary><strong>kwc.py · 模型输入、权重与编译产物</strong></summary>

`python3 tools/kwc.py <input_mlir> --out-dir <dir> [选项]`

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `input_mlir` | 必填位置参数 | 输入的静态计算图文件，如 `examples/04_mlp_2layer_fp16_nk.mlir`。 |
| `--out-dir <dir>` | 必填 | 指定 AOT 模型包的输出目录。 |
| `--weights-dir <dir>` | 按需指定 | 按权重的 `source` 名称读取 `<source>.bin`。FX 和 ONNX 前端均将原始权重写入 `weights_raw/`。 |
| `--init-seed <int>` | 按需指定 | 用固定种子生成演示权重。模型含权重时需提供权重目录或种子，同时指定时优先读取目录。 |
| `--dump-ir-dir <dir>` | 不导出 | 保存本次编译的 `*.kw.mlir`、`*.kw_rt.mlir` 和 `*.ll`。 |
| `--keep-temps` | 关闭 | 在模型包目录中保留中间 MLIR、LLVM IR 和目标文件。 |
| `--kw-opt <path>` | 自动查找 | 优先使用 `build/compiler/bin/kw-opt`，其次查找 `PATH`。 |
| `--runtime-dir <dir>` | `build/runtime` | 指定 `libkernelweave_cuda_rt.so` 所在目录，链接时写入 RPATH。 |
| `--verbose` | 关闭 | 打印编译过程中执行的工具链命令。 |
| `-h`、`--help` | — | 查看编译驱动的参数说明。 |

</details>

<details>
<summary><strong>kwc.py · 图融合、GEMM 分发与显存规划</strong></summary>

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `--prepack` / `--no-prepack` | 关闭 | 将符合 WMMA 分发条件的静态 FP16 权重从 NK 预打包为 KN。 |
| `--fuse-bias-relu` / `--no-fuse-bias-relu` | 关闭 | 融合 Bias Add 和 ReLU。 |
| `--fuse-bias-relu-cast` / `--no-fuse-bias-relu-cast` | 关闭 | 将 FP32 → FP16 转换并入 Bias + ReLU，可独立开启，也可接在上一个融合之后。 |
| `--fuse-silu-mul` / `--no-fuse-silu-mul` | 关闭 | 融合 SiLU 与逐元素乘法，支持交换乘法的两个输入。 |
| `--gemm-policy <name>` | `work` | 设定预打包与分发共用的评分策略。设 `W = M × N × K`，`U` 为 Tile 覆盖率，`work` 取 `W`，`linear-util` 取 `W × U`，`power-util` 取 `W × U^α`。 |
| `--gemm-util-alpha <float>` | `0.5` | 设置 `power-util` 的指数 α，须为有限非负数。 |
| `--min-wmma-work <int>` | `1048576` | WMMA 的最低评分。低于该值时选择 Tiled。 |
| `--small-tile-dim-limit <int>` | `1024` | M 或 N 小于该值时采用 64×64 的 WMMA Tile，否则采用 128×128。 |
| `--plan-memory-mode <mode>` | `none` | `none` 动态分配，`linear` 线性预分配，`reuse` 根据生命周期复用地址。 |

</details>

<details>
<summary><strong>kw-run · 模型加载、CUDA Graph 与性能测量</strong></summary>

`./build/runtime/kw-run --model-dir <dir> [选项]`

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `--model-dir <dir>` | 必填 | 加载 `kwc.py` 输出的模型包。 |
| `--input <file>` | 自动生成 | 为第一个输入张量读取原始二进制数据，字节数须与清单一致。其余输入自动生成。 |
| `--output <file>` | 不写文件 | 将第一个输出张量按原始字节写入文件。 |
| `--cuda-graph` | 关闭 | 捕获并回放 CUDA Graph，校验首个输出与普通前向执行一致。 |
| `--warmup <N>` | `5` | 正式计时前的预热次数。 |
| `--iters <N>` | `20` | 每轮执行次数。设为 `0` 时仍执行前向计算，跳过预热和计时。 |
| `--rounds <N>` | `1` | 计时轮数，至少为 1。每轮计算单次推理的平均耗时，再跨轮统计中位数、最小值和最大值。 |

</details>

<details>
<summary><strong>kw-opt · 单独运行编译 Pass 与查看中间 IR</strong></summary>

| 阶段 | 项目自定义 Pass | 作用 |
| --- | --- | --- |
| 图校验 | `--kw-verify-graph` | 校验输入计算图。 |
| 权重布局 | `--kw-prepack-weights` | 改写权重布局与引用，由 `kwc.py` 在打包时执行数据重排。 |
| 图融合 | `--kw-fuse-bias-relu`、`--kw-fuse-bias-relu-cast`、`--kw-fuse-silu-mul` | 独立选择要运行的融合。 |
| GEMM 分发 | `--kw-dispatch-gemm` | 为矩阵乘法标注候选实现。 |
| 运行时降级 | `--kw-lower-to-rt` | 将张量计算转换为显式缓冲区操作。 |
| 显存规划 | `--kw-plan-memory=mode=reuse` | `mode` 可选 `none`、`linear` 或 `reuse`。 |
| LLVM 降级 | `--kw-lower-to-llvm` | 生成 LLVM 方言形式的运行库调用与模型入口。 |

预打包和 GEMM 分发均接受 `gemm-policy`、`gemm-util-alpha`、`min-wmma-work`、`small-tile-dim-limit`。直接使用 `kw-opt` 时，两处应传入相同的策略参数。以下命令将静态显存规划后的 IR 打印到终端。

```bash
./build/compiler/bin/kw-opt examples/04_mlp_2layer_fp16_nk.mlir \
    --kw-verify-graph --kw-prepack-weights="gemm-policy=work" \
    --canonicalize --symbol-dce --kw-fuse-bias-relu \
    --kw-dispatch-gemm="gemm-policy=work" \
    --kw-lower-to-rt --kw-plan-memory=mode=reuse
```

可在输出中查看 `kw_rt.gemm` 的 `candidate`、`kw_rt.workspace_view` 的 `offset` 和函数的 `kw.workspace_bytes`。其他 MLIR 通用选项可用 `./build/compiler/bin/kw-opt --help` 查看。

</details>

# KernelWeave —— 基于 MLIR 的端到端静态推理图 AOT 编译器

KernelWeave 是一个基于 MLIR 18 C++ 构建的 **端到端静态推理图 AOT 编译器**。

## 1. 项目简介

`KernelWeave` 致力于打通“静态计算图优化 → 自定义 MLIR 多层降级 → 独立 AOT 产物（`model.so`）→ 真实 GPU 算子执行”的完整编译链，并围绕真实测量到的硬件约束做可归因的性能优化：

- 编译期权重布局重排：针对 `[N, K]` 存储的转置权重，在编译期离线重排为连续 `[K, N]` 字节并改写 IR 引用，使满足条件的 FP16 Linear 在运行期切回 WMMA Tensor Core 路径。
- 编译期与运行期共享分发策略：将 `min_wmma_work`、`small_tile_dim_limit` 等硬件阈值收口到统一配置头，编译器 Pass 与底层 CUDA Runtime 共用同一套选择规则，并支持命令行覆盖，不写死单卡特例。
- 脱离 Python 的 AOT 部署：通过自研 `kw` 图方言、`kw_rt` 运行时方言、`TypeConverter` 与统一 C ABI `KwTensorDesc`，将计算图编译为主机端动态库 `model.so` + 打包权重，链接独立的纯裸指针 CUDA 运行库 `libkernelweave_cuda_rt.so`（不依赖 PyTorch/ATen）。

在架构定位上，`KernelWeave` 按通用、可扩展的编译底座设计：前端通过统一图级规范解耦（后续可扩展 `torch.fx` / ONNX），底层通过统一 C ABI 解耦（后续可扩展 `Softmax`、`LayerNorm`、量化支持或替换底层运行库）。

## 2. 系统架构

整条编译链区分纵向三层顺序降级（`kw -> kw_rt -> LLVM`）与横向多候选 kernel 分发：

```text
[模型与权重入口]
  手写静态 .mlir（V1） / PyTorch torch.fx 导出（V2） / ONNX（规划）
        │  产出：model.mlir + weights.bin + weights.json
        ▼
[第 1 层：kw Graph Dialect（kw.*）—— 图级校验、布局优化、融合与分发]
  - kw.weight / kw.get_weight / kw.transpose / kw.matmul / kw.bias_add / kw.relu / kw.cast / kw.bias_relu
  - 复用 MLIR --canonicalize / --cse / --symbol-dce 与自定义图 Pass
        │  TypeConverter（tensor -> !kw_rt.buffer）+ 显式 alloc/dealloc 生命周期
        ▼
[第 2 层：kw_rt Runtime Dialect（kw_rt.*）—— 设备缓冲与后端调用抽象]
  - kw_rt.alloc / kw_rt.dealloc / kw_rt.get_weight / kw_rt.gemm / kw_rt.bias_add / kw_rt.relu / kw_rt.cast / kw_rt.bias_relu
        │  ConversionTarget + applyFullConversion
        ▼
[第 3 层：LLVM Dialect → AOT 编译链接]
  - 栈上打包统一 C ABI KwTensorDesc，降级为 llvm.call @kw_rt_*
  - mlir-translate → LLVM IR → 编译链接生成 model.so + weights_packed.bin/json
        │
        ▼
[独立薄 CUDA Runtime：libkernelweave_cuda_rt.so（nvcc -arch=sm_120）]
  - 纯裸指针 + cudaStream_t + cudaMallocAsync/cudaFreeAsync（零 PyTorch/ATen 依赖）
  - 路由至 WMMA 128x128 / WMMA 64x64 / v1 tiled fallback 及后续扩展算子
        │
        ▼
[GPU 执行与验证]
  - 纯 C++ AOT Runner（kw-run） / Python ctypes 零拷贝对拍与 nsys/ncu 归因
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
│   ├── Transforms/                  # 图校验、分发、预打包、融合与降级 Pass
│   └── Runtime/                     # libkernelweave_cuda_rt.so 与裸指针 CUDA kernels
├── tools/                           # kw-opt、kwc.py 离线编译驱动、纯 C++ kw-run 执行器
├── examples/                        # 静态计算图样例（FP32/FP16 Linear 与两层 MLP）
├── test/                            # MLIR lit + FileCheck 回归测试
├── tests/
│   ├── runtime/                     # 独立纯 C++ GPU 运行库单测（test_cuda_rt）
│   └── e2e/                         # 端到端 AOT GPU 闭环对拍测试（test_v1_e2e / test_v2_fp16_e2e）
├── scripts/                         # 环境隔离与一键构建验收脚本
└── experiments/                     # 立项预打包 A/B 实验与实测原始数据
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

一键执行全链路构建与 6 步自动化回归（MLIR 编译器构建 → 15/15 `lit` 测试 → CUDA 运行库与 `kw-run` 构建 → 13 组运行库单测 → FP32 & FP16 端到端 AOT 真卡对拍与种子稳定性校验 → 三层 IR 导出到本地 `ir_dumps/`）：

```bash
bash scripts/02_build_and_check.sh
```

独立命令行编译并加载 `model.so` 在 GPU 上运行：

```bash
# 从原始 NK 布局静态图出发，开启 --prepack 与 --fuse-bias-relu 由编译器自动完成权重预打包、Bias-ReLU 融合与 WMMA 分发
python3 tools/kwc.py examples/04_mlp_2layer_fp16_nk.mlir --prepack --fuse-bias-relu --init-seed 42 --out-dir build/demo_mlp_fp16

# 零 Python / 零 MLIR 的纯 C++ 进程动态加载 model.so 并在 GPU 上执行与计时
./build/runtime/kw-run --model-dir build/demo_mlp_fp16 --warmup 10 --iters 50
```

当前实测通过内容（RTX 5060 `sm_120`，截至 V2.3）：
- `build/compiler/bin/kw-opt`（`kw` / `kw_rt` 双层方言，含显式 `kw.cast`/`kw_rt.cast`、1D～4D ABI 校验、恒等返回异步 D2D 拷贝、`--kw-prepack-weights` 编译期权重预打包、`--kw-fuse-bias-relu` 独立算子融合与共享策略分发）编译通过，`check-kw` 15/15 `lit` + `FileCheck` 测试全部通过。
- `build/runtime/libkernelweave_cuda_rt.so` 编译通过，`test_cuda_rt` 13/13 组独立 GPU 单测通过（覆盖 FP32 tiled、FP16 tiled、WMMA 64/128-tile aligned & general、输入未 16B 对齐回退 `tiled`、输出未 32B 对齐降级 `general`、`cast` 与对齐/奇数尾块 `bias_relu` 融合逐位一致校验）。
- 端到端 AOT 闭环验证全部通过（`test_v1_e2e` 3/3 + `test_v2_fp16_e2e` 11/11 + `test_kwc_seed_stability` 通过；每组均经 `kwc.py` 编译产出 `model.so` + 256B 对齐 `weights.bin/json`，再拉起全新纯 C++ `kw-run` 进程在真卡运行，并与独立 CPU `double` 参考逐元素对拍）：

| 用例 | 模型结构、精度与编译期决策 | `weights.bin` | 最大绝对误差（vs CPU `double`） |
| --- | --- | ---: | ---: |
| `01_single_linear_fp32` | FP32 Linear `128x128 -> 256` (`tiled`) | 132,096 B | `1.669e-6` |
| `02_mlp_2layer_fp32` | FP32 MLP `128x128 -> 256 -> 64` (`tiled`) | 197,888 B | `5.722e-6` |
| `03_mlp_2layer_odd_fp32` | FP32 奇数尾块 MLP `37x131 -> 259 -> 67` (`tiled`) | 207,116 B | `4.292e-6` |
| `04_mlp_2layer_fp16_nk` (`--no-prepack`) | FP16 MLP `128x128 -> 256 -> 64` (`tiled` + `tiled`) | 99,584 B | `3.048e-5` |
| `04_mlp_2layer_fp16_nk` (`--prepack`) | FP16 MLP 自动预排 KN（`wmma_64_aligned` + `wmma_64_aligned`） | 99,584 B | `1.194e-4` |
| `04_mlp_2layer_fp16_nk` (`--prepack --fuse-bias-relu`) | FP16 MLP 自动预排 KN + 第 1 层 `Bias-ReLU` 融合（`alloc/dealloc` 5→4，vs 未融合 `0.000e+00` 逐位一致） | 99,584 B | `6.089e-5` |
| `06_mlp_2layer_odd_fp16_nk` (`--prepack`) | FP16 奇数 MLP 同模型混合决策（第 1 层 `wmma_64_general`，第 2 层 `<1M` 保持 `tiled`） | 104,460 B | `6.047e-5` |

（注：短轮次回归测试耗时受小矩阵频率抖动影响，正式端到端性能与 `nsys`/`ncu` 消融结论将在 V2.4 统一采集归档。）

## 6. 开发进度与后续规划

- [x] 立项实验：FP16 权重预打包同轮 A/B 基准与 `nsys` 真实 kernel 核对
- [x] V1.1：双构建目录隔离、公共 `ABI.h` / `GemmDispatchPolicy.h`、空壳 `kw-opt` 与独立 CUDA Runtime GPU 单测
- [x] V1.2：第 1 层 `kw` 图方言（6 个结构化 Op）、图级合法性校验 Pass 与共享策略分发 Pass
- [x] V1.3：第 2 层 `kw_rt` 运行时方言、`TypeConverter`、显存生命周期插入与 LLVM Dialect 降级
- [x] V1.4：`kwc` AOT 编译驱动、`weights.bin/json` 打包与纯 C++ `kw-run` 独立加载执行闭环（FP32 单 Linear + 常规/奇数尾块两层 MLP 全通过）
- [x] V2.1：FP16 显式精度语义（`kw.cast`/`kw_rt.cast`）、WMMA 64/128-tile 移植与细粒度运行期对齐保护、FP16 NK/KN 端到端对拍通过
- [x] V2.2：编译期权重预打包优化 Pass（`--kw-prepack-weights`）、共享权重局部改写、阈值覆盖与同模型混合决策验证通过
- [x] V2.3：独立 Bias-ReLU 算子融合 Pass（`--kw-fuse-bias-relu`）、`kw.bias_relu`/`kw_rt.bias_relu`、融合 CUDA Kernel 与真卡逐位一致对拍通过
- [ ] V2.4：A/B/C/D 四组控制变量消融实验与 `nsys`/`ncu` 硬件性能归因
- [ ] V2.5：轻量 `torch.fx` 前端导出与 Python `ctypes` 零拷贝双参考对拍
- [ ] V3+：增量扩展 `Softmax` 验证可扩展性、按需显存复用 Pass、ONNX 前端与量化方向探索

当前状态：V1 全链路与 V2.1～V2.3（FP16 WMMA 执行路径 + 编译期权重预打包 + 独立 Bias-ReLU 算子融合）已完成并通过真卡验证，下一阶段将推进 V2.4 四组控制变量消融实验与 `nsys`/`ncu` 硬件归因。

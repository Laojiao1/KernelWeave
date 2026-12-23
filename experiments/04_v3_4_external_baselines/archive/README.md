# KernelWeave V3.4 实验结果档案

本目录保存 V3.4 最终验收修复后的精简文本与 CSV 实验档案（不包含 `model.so`、`weights.bin`、`.nsys-rep`、`.sqlite` 或构建目录），用于开源复现、数值复算与后续回归对照。

## 硬件与软件环境

- Git 基线：`23c01aa`（`V3.3`，在此基础上新增 `experiments/04_v3_4_external_baselines/` 与 `README.md` 更新）
- GPU / 驱动：`NVIDIA GeForce RTX 5060 Laptop GPU`（`sm_120`），Driver `576.65`
- CUDA Toolkit：`12.8.61`（`/usr/local/cuda/bin/nvcc`）
- 编译器：`g++ 9.4.0`（Ubuntu 20.04），LLVM/MLIR `18.1.8`
- PyTorch 环境：`/home/laojiao/miniconda3/envs/triton/bin/python`（Python `3.10.20`，PyTorch `2.11.0+cu128`）
- Profiling 工具：`NVIDIA Nsight Systems 2026.1.2.63`，`cuobjdump`，`ptxas`
- 说明：WSL2 驱动未暴露 `sm_120` 计数器库，`ncu` 不可用；静态资源与寄存器溢出证据由 `cuobjdump --dump-resource-usage` 与 `ptxas -v` 提供。

## 复现实验

在项目根目录执行。先按[项目说明](../../../README.md)构建编译器与运行库，再按顺序运行下列命令。前两步准备单算子二进制和整图部署包，第三步会重新采集时间线并覆盖同名临时文件。PyTorch 和 Profiling 均在 `scripts/01_env.sh` 之外运行。

```bash
exp=experiments/04_v3_4_external_baselines
py=/home/laojiao/miniconda3/envs/triton/bin/python
bash "$exp/run_gemm_vs_cublas.sh"
"$py" "$exp/bench_e2e_vs_pytorch.py"
bash "$exp/profile_v3_4_nsys.sh"
```

单算子用 `nvcc -O3 -std=c++17 -arch=sm_120` 编译，链接 KernelWeave 运行库、cuBLAS 和 cuBLASLt。[完整编译命令](../run_gemm_vs_cublas.sh) 与[采集脚本](../profile_v3_4_nsys.sh)分别记录了基准编译参数和运行库 Kernel 的 `ptxas -v` 检查参数。后者沿用 `build/runtime/compile_commands.json` 中的优化、架构和预处理选项。

正式测量写入 `results/`，归档目录 `archive/` 由人工核对后更新。单算子只在两种输出精度、全部形状、路径和模式均完成时更新正式 CSV。整图要求六个模型、四种变体、默认 8 轮。使用筛选参数、`--skip-fp16-out` 或非默认轮次均不会覆盖对应的正式 CSV。

若已保留 `/tmp/kw_nsys_v3_4/` 下的六份 Graph SQLite，可单独运行[时间线汇总脚本](../summarize_graph_timeline.py)，无需重新采集。默认更新 `results/profile/` 下的三份 Graph 表，支持 `--sqlite-dir` 和 `--out-dir` 指定其他目录。

```bash
"$py" "$exp/summarize_graph_timeline.py"
```

## 对标口径与评价标准

- 单算子外部库边界：`cuBLASLt` 通过 `cublasLtMatmulAlgoGetHeuristic` 最多返回 1 个默认启发式候选算法，Workspace 上限为 32 MiB；未做多算法搜索或自动调优。报告同时区分 `FP32-out`（主口径）与 `FP16-out`（附加口径，`KernelWeave = GEMM + Cast`）、`eager` 与 `graph`、`KN` 与 `NK` 布局、`cuBLAS` 与 `cuBLASLt`，并列出 4 条外部基线中最快路径（`best_ext_path`）。
- 整图精度语义差异：原生 PyTorch 模型全程保持 FP16 输入/中间激活/输出；KernelWeave 当前按 `FP16` 输入与权重、`FP32` 累加与中间计算（必要时经显式 `kw.cast` 转换回 `FP16`）、`FP32` 最终输出执行。两边的舍入位置不同，整图对比反映各自实际执行流程。
- V2 配置基线说明：`kw_v2_eager` 由当前编译器关闭 `plan-memory`（`none`）、关闭 `CUDA Graph`、关闭 `SiLU+Mul` 融合编译而成（保留 `prepack` 与 `bias-relu` 融合）。对于历史 V2 尚未支持的 `SwiGLU`、`Softmax` 模型，应称为“V2 配置基线”。
- V3 默认配置：沿用 V3.3 收口结论，`--gemm-policy=work`（`min_wmma_work=1048576`），`--no-fuse-bias-relu-cast`（保持默认关闭）。
- **如何复算**　每轮用 CUDA Event 测量同一流上连续 `iters` 次执行的总时间，结束事件同步后除以次数。取 7 组均摊延迟的中位数写入逐轮表。按路径再取外层中位数，单算子达成率为 `外部延迟 / KW 延迟 × 100%`，整图加速比为 `基线延迟 / KW-V3 延迟`。胜负平按相同 `repeat` 配对，`best_ext_path` 固定为该形状、精度和执行模式下外层中位数最低的外部路径。
- 轮换与稳定性判据在实验前固定。
  - 单算子：5 条路径循环轮换 `10` 轮（每条路径在每个位置出现 `2` 次），内层 `7` 轮取中位数；工程平局容差 `tol = max(0.3 us, 3% * min(a, b))`，`>= 8/10` 同向明确胜出视为稳定。
  - 整图：4 种变体循环轮换 `8` 轮（每种变体在每个位置出现 `2` 次），内层 `7` 轮取中位数；相同平局容差下 `>= 6/8` 同向明确胜出视为稳定。
  - 上述判据属于工程稳定性评价标准，不等同于统计显著性检验。
- 数值验证容差：
  - 单算子 `FP32-out`：`atol=2e-3, rtol=0`（拒绝 NaN/Inf）。
  - 单算子 `FP16-out`：`atol=2e-3, rtol=2e-3`（拒绝 NaN/Inf；`decode_m16` 在 `[8, 16)` 区间 FP16 1 ULP 为 `7.8125e-3`）。
  - 单算子 `Graph` 使用 `0xFF`（`-NaN`）哨兵覆写输出缓冲后真实回放，同时校验对 `cublas_kn` 参考和同路径 `Eager` 输出的一致性。
  - 整图：`KW-V3` vs `KW-V2` 逐字节 `bit-exact`；`KW-V3` vs 原生 PyTorch FP16 `allclose(atol=5e-3, rtol=2e-3)`；PyTorch `CUDAGraph` 经 `-999.0` 哨兵覆写并真实回放验证（`atol=2e-3, rtol=2e-3`）。

## 档案文件清单

- `v3_4_gemm_fp32out.csv` / `v3_4_gemm_fp32out_raw.csv`：单算子 `FP32-out` 汇总（14 行）与逐轮原始数据（700 行）。
- `v3_4_gemm_fp16out.csv` / `v3_4_gemm_fp16out_raw.csv`：单算子 `FP16-out` 汇总（14 行）与逐轮原始数据（700 行）。
- `v3_4_e2e_vs_pytorch_summary.csv` / `v3_4_e2e_vs_pytorch_raw.csv`：整图汇总（6 行）与逐轮原始数据（192 行）。
- `profile/cuobjdump_resources.txt`：`libkernelweave_cuda_rt.so` 静态资源报告（`REG`/`SHARED`/`STACK`/`LOCAL`）。
- `profile/ptxas_resource_usage.txt`：按正式 Runtime CMake 编译参数收集的 `ptxas -v` 直接溢出报告（21/21 入口函数均为 `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`）。
- `profile/model_hashes.txt`：三个模型各采集 Eager 和 Graph 两种执行方式，共六条参数与输入 SHA-256 记录。全部六个模型的哈希见整图汇总表。
- `profile/graph_timeline_gap_summary.csv`：`mlp_512`、`swiglu_ffn_res`、`linear_2048` 稳态 20 次 Graph 回放的核忙时、跨度与间隙汇总。
- `profile/*_cuda_gpu_kern_sum.csv` / `profile/*_cuda_api_sum.csv`：15 组 `nsys` Kernel 与 CUDA API 汇总（含 `pt_graph` 节点级追踪）。

### 如何核对稳态时间线

`*_cuda_gpu_kern_sum.csv` 覆盖整个采集区间。KernelWeave 的 32 次前向含 1 次普通前向、1 次回放验证、10 次预热和 20 次正式回放。PyTorch Graph 只采集 20 次正式回放。下面的统计和上面的时间线总表都按 `correlationId` 分组，取最后 20 次回放，要求单流、无重叠且节点次序一致。

- [逐边间隙](profile/graph_edge_gap_summary.csv) 共 25 行。`intra` 是同次回放内相邻节点的间隔，每条边 20 个样本。`inter` 是本次末节点到下次首节点的间隔，每组 19 个样本。
- [稳态 Kernel](profile/graph_steady_kernel_summary.csv) 共 20 行。相同核名合并统计，`node_indices` 以 `|` 分隔从 0 开始的节点序号。例如 SwiGLU 的三个同名 GEMM 在 20 次回放中共执行 60 次。

按 `tag` 和节点序号对照两表。`e2e_mlp_512_pt_graph` 的边 `1 → 2` 对应 ReLU 到第二次 GEMM，中位间隙为 5.073 μs。[整次回放](profile/graph_timeline_gap_summary.csv)的内部总间隙中位数为 5.233 μs。各列中位数分别统计，不能直接相加还原另一列或正式基准延迟。窗口忙时占比只描述该采集窗口中 Kernel 执行时间的占比，不能据此判断 SM 利用率。

## 验收检查摘要

1. 6 个模型跨进程随机种子复现（初始全局种子 `111` vs `999999`）：全部参数与输入 SHA-256 一致。
2. 单算子数值验证：`eager_checks=70`、`graph_checks=70` 全部通过，全部 `graph_vs_eager=0.00e+00`。
3. 整图数值验证：6/6 模型 `KW-V3` vs `KW-V2` 逐字节 `bit-exact`，`KW-V3` vs PyTorch 最大绝对误差 `2.44e-04`。
4. 独立复算：从 3 份原始 CSV 独立重算全部汇总行（中位数、TFLOPS、达成率、加速比、胜负平计数），零不一致。
5. 哈希一致：三种模型各自两条 Profiling 记录的种子及参数、输入哈希均与整图汇总表对应行一致。
6. 寄存器溢出：`ptxas -v` 确认 21/21 入口函数无局部内存溢出。
7. 运行时依赖隔离：`ldd` 确认 `libkernelweave_cuda_rt.so` 与 `kw-run` 均无 `cublas`、`cublasLt`、`torch` 依赖。

| 模型 | seed | `weights_sha256`（前 16 位） | `input_sha256`（前 16 位） |
|---|---:|---|---|
| `mlp_small` | 3411 | `304cc7382ad79c61` | `7929f2eb0b5c535d` |
| `mlp_odd` | 3412 | `53286c0d200d8b41` | `91664d70f534e184` |
| `mlp_512` | 3413 | `63361c838d5bbfa0` | `6d25a2a530473da8` |
| `linear_2048` | 3414 | `7e44a9a307876509` | `31abf94f9d6910b9` |
| `swiglu_ffn_res` | 3415 | `561bf9544a4aa107` | `137cc4c19c9ba7c3` |
| `linear_softmax_2048` | 3416 | `630e94763b9932fd` | `d10a2583a347c2bb` |

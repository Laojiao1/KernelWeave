"""KernelWeave 立项实验：FP16 权重离线预打包（[N,K] -> [K,N]）同轮 A/B 基准与 kernel 核对。"""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
import triton.testing


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = SCRIPT_DIR / "results" / "prepack_ab.csv"
DEFAULT_OPERATOR_ENGINE = SCRIPT_DIR.parents[2] / "OperatorEngine"

# 7 组代表性 FP16 shape，覆盖 <1M 回退、WMMA 64 aligned/general、decode 小 M 和 WMMA 128 大矩阵。
CASES: dict[str, tuple[int, int, int]] = {
    "tiny_64": (64, 64, 64),
    "mlp_small": (128, 256, 128),
    "odd_tail": (131, 259, 137),
    "square_512": (512, 512, 512),
    "decode_m1": (1, 4096, 4096),
    "decode_m16": (16, 4096, 4096),
    "square_2048": (2048, 2048, 2048),
}


def load_my_ops(operator_engine_dir: Path):
    """按需挂载 OperatorEngine 路径并导入已编译扩展，保持原仓库零修改。"""
    try:
        import my_ops  # type: ignore
        return my_ops
    except ImportError:
        if operator_engine_dir.exists():
            sys.path.insert(0, str(operator_engine_dir))
            import my_ops  # type: ignore
            return my_ops
        raise RuntimeError(
            f"无法导入 my_ops，请通过 PYTHONPATH 指向 OperatorEngine 或检查路径：{operator_engine_dir}"
        )


def expected_packed_path(M: int, N: int, K: int) -> str:
    """按 OperatorEngine 现有 selector 规则给出预打包后的预期路径（仅作对照，以 nsys 实测为准）。"""
    if M * N * K < 1024 * 1024:
        return "v1_tiled"
    if M < 1024 or N < 1024:
        if M % 64 == 0 and N % 64 == 0 and K % 32 == 0:
            return "wmma_64_aligned"
        return "wmma_64_general"
    if M % 128 == 0 and N % 128 == 0 and K % 32 == 0:
        return "wmma_128_aligned"
    return "wmma_128_general"


def make_inputs(M: int, N: int, K: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造同份 FP16 输入 X[M,K]、原始权重 W[N,K] 以及一次性预打包权重 W_packed[K,N]。"""
    torch.manual_seed(seed)
    # 按 1/sqrt(K) 缩放，防止大 K（如 4096）下点积幅值过大放大 FP16 舍入误差。
    scale = 1.0 / math.sqrt(K)
    x = (torch.randn((M, K), device="cuda", dtype=torch.float32) * scale).to(torch.float16).contiguous()
    w = (torch.randn((N, K), device="cuda", dtype=torch.float32) * scale).to(torch.float16).contiguous()
    # transpose 只翻转 stride 不拷贝内存，必须调用 contiguous 才真正重排为连续 [K,N] 字节。
    w_packed = w.transpose(0, 1).contiguous()

    assert x.is_contiguous() and w.is_contiguous() and w_packed.is_contiguous()
    assert x.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0 and w_packed.data_ptr() % 16 == 0
    return x, w, w_packed


def verify_case(x: torch.Tensor, w: torch.Tensor, w_packed: torch.Tensor) -> dict[str, float]:
    """在计时前校验原路径、预打包路径与 PyTorch 参考的数值一致性。"""
    out_nk_fp32 = torch.ops.my_ops.gemm(x, w, True)
    out_kn_fp32 = torch.ops.my_ops.gemm(x, w_packed, False)
    ref_mm_fp32 = torch.mm(x, w.transpose(0, 1), out_dtype=torch.float32)

    out_kn_fp16 = out_kn_fp32.to(torch.float16)
    ref_linear_fp16 = F.linear(x, w)

    err_nk_vs_kn = float((out_nk_fp32 - out_kn_fp32).abs().max().item())
    err_kn_vs_mm = float((out_kn_fp32 - ref_mm_fp32).abs().max().item())
    err_kn_vs_linear = float((out_kn_fp16 - ref_linear_fp16).abs().max().item())

    # v1_tiled 按标量顺序累加，WMMA 按 16x16x16 分块累加，允许极小浮点结合律舍入差。
    assert torch.allclose(out_nk_fp32, out_kn_fp32, atol=5e-3, rtol=5e-3), (
        f"nk vs kn 数值偏差超限: max_abs_err={err_nk_vs_kn:.6f}"
    )
    assert torch.allclose(out_kn_fp32, ref_mm_fp32, atol=5e-3, rtol=5e-3), (
        f"kn vs torch.mm 数值偏差超限: max_abs_err={err_kn_vs_mm:.6f}"
    )
    assert torch.allclose(out_kn_fp16, ref_linear_fp16, atol=1e-2, rtol=1e-2), (
        f"kn_fp16 vs F.linear 数值偏差超限: max_abs_err={err_kn_vs_linear:.6f}"
    )

    return {
        "max_err_nk_vs_kn": err_nk_vs_kn,
        "max_err_kn_vs_torch_mm": err_kn_vs_mm,
        "max_err_kn_vs_torch_linear": err_kn_vs_linear,
    }


def do_bench_ms(fn: Callable[[], torch.Tensor], warmup_ms: int, repeat_ms: int) -> float:
    """使用 CUDA Event 驱动的 Triton benchmark 工具返回中位数 GPU 耗时（ms）。"""
    return float(triton.testing.do_bench(fn, warmup=warmup_ms, rep=repeat_ms))


def run_benchmark(
    selected_cases: list[str], warmup_ms: int, repeat_ms: int, output_csv: Path
) -> None:
    rows: list[dict[str, object]] = []

    header = (
        f"{'case':<12} {'shape(M,N,K)':<16} {'expect':<16} "
        f"{'pack(ms)':>9} {'nk_g(ms)':>9} {'kn_g(ms)':>9} {'g_spd':>7} "
        f"{'nk_l(ms)':>9} {'kn_l(ms)':>9} {'l_spd':>7} "
        f"{'cast%':>7} {'torch_l':>9} {'breakeven':>9}"
    )
    print(header)
    print("=" * len(header))

    for idx, case_name in enumerate(selected_cases):
        M, N, K = CASES[case_name]
        x, w, w_packed = make_inputs(M, N, K, seed=idx)
        errs = verify_case(x, w, w_packed)

        # 1. 一次性离线打包代价：对原始 [N,K] 权重执行转置并重排为连续 [K,N]。
        pack_once_ms = do_bench_ms(lambda: w.transpose(0, 1).contiguous(), warmup_ms, repeat_ms)

        # 2. 纯 GEMM 对照（统一 FP32 输出，剥离 cast 影响）。
        nk_gemm_ms = do_bench_ms(lambda: torch.ops.my_ops.gemm(x, w, True), warmup_ms, repeat_ms)
        kn_gemm_ms = do_bench_ms(lambda: torch.ops.my_ops.gemm(x, w_packed, False), warmup_ms, repeat_ms)
        torch_mm_fp32_ms = do_bench_ms(
            lambda: torch.mm(x, w.transpose(0, 1), out_dtype=torch.float32), warmup_ms, repeat_ms
        )

        # 3. 完整无 Bias Linear 对照（统一 FP16 输出，包含 FP32 -> FP16 转换开销）。
        nk_linear_ms = do_bench_ms(
            lambda: torch.ops.my_ops.gemm(x, w, True).to(torch.float16), warmup_ms, repeat_ms
        )
        kn_linear_ms = do_bench_ms(
            lambda: torch.ops.my_ops.gemm(x, w_packed, False).to(torch.float16), warmup_ms, repeat_ms
        )
        torch_linear_fp16_ms = do_bench_ms(lambda: F.linear(x, w), warmup_ms, repeat_ms)

        gemm_speedup = nk_gemm_ms / kn_gemm_ms
        linear_speedup = nk_linear_ms / kn_linear_ms
        cast_overhead_ms = kn_linear_ms - kn_gemm_ms
        cast_share_pct = (cast_overhead_ms / kn_linear_ms) * 100.0 if kn_linear_ms > 0 else 0.0
        gemm_gain_ms = nk_gemm_ms - kn_gemm_ms
        break_even_runs = math.ceil(pack_once_ms / gemm_gain_ms) if gemm_gain_ms > 0 else -1

        exp_path = expected_packed_path(M, N, K)
        row = {
            "case": case_name,
            "M": M,
            "N": N,
            "K": K,
            "work_mnk": M * N * K,
            "weight_kb": round(N * K * 2 / 1024.0, 2),
            "expected_packed_path": exp_path,
            "pack_once_ms": pack_once_ms,
            "nk_gemm_ms": nk_gemm_ms,
            "kn_gemm_ms": kn_gemm_ms,
            "torch_mm_fp32_ms": torch_mm_fp32_ms,
            "gemm_speedup_kn_vs_nk": gemm_speedup,
            "kn_gemm_vs_torch_mm": torch_mm_fp32_ms / kn_gemm_ms,
            "nk_linear_ms": nk_linear_ms,
            "kn_linear_ms": kn_linear_ms,
            "torch_linear_fp16_ms": torch_linear_fp16_ms,
            "linear_speedup_kn_vs_nk": linear_speedup,
            "kn_linear_vs_torch_linear": torch_linear_fp16_ms / kn_linear_ms,
            "cast_overhead_ms": cast_overhead_ms,
            "cast_share_pct": cast_share_pct,
            "break_even_runs": break_even_runs,
            **errs,
        }
        rows.append(row)

        be_str = str(break_even_runs) if break_even_runs > 0 else "N/A"
        print(
            f"{case_name:<12} {f'{M}x{N}x{K}':<16} {exp_path:<16} "
            f"{pack_once_ms:9.4f} {nk_gemm_ms:9.4f} {kn_gemm_ms:9.4f} {gemm_speedup:6.2f}x "
            f"{nk_linear_ms:9.4f} {kn_linear_ms:9.4f} {linear_speedup:6.2f}x "
            f"{cast_share_pct:6.1f}% {torch_linear_fp16_ms:9.4f} {be_str:>9}"
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved CSV: {output_csv}")


def run_profile_once(selected_cases: list[str], profile_path: str) -> None:
    """专供 nsys 抓真实启动 kernel：避免跑大量重复迭代，只执行单次预热 + 单次正式发射。"""
    for idx, case_name in enumerate(selected_cases):
        M, N, K = CASES[case_name]
        x, w, w_packed = make_inputs(M, N, K, seed=idx)

        def call_target() -> None:
            if profile_path in ("all", "nk_gemm"):
                torch.cuda.nvtx.range_push(f"{case_name}:nk_gemm")
                _ = torch.ops.my_ops.gemm(x, w, True)
                torch.cuda.nvtx.range_pop()
            if profile_path in ("all", "kn_gemm"):
                torch.cuda.nvtx.range_push(f"{case_name}:kn_gemm")
                _ = torch.ops.my_ops.gemm(x, w_packed, False)
                torch.cuda.nvtx.range_pop()
            if profile_path in ("all", "kn_linear_fp16"):
                torch.cuda.nvtx.range_push(f"{case_name}:kn_linear_fp16")
                _ = torch.ops.my_ops.gemm(x, w_packed, False).to(torch.float16)
                torch.cuda.nvtx.range_pop()

        # 先跑一次预热完成 CUDA 上下文初始化，再同步后执行被记录的正式发射。
        torch.cuda.nvtx.range_push(f"{case_name}:warmup")
        call_target()
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()

        torch.cuda.nvtx.range_push(f"{case_name}:profile_measured")
        call_target()
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()

        print(f"Profiled once: {case_name} ({M}x{N}x{K}), path={profile_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=list(CASES.keys()), help="只运行指定 case，可重复传入")
    parser.add_argument("--warmup-ms", type=int, default=100)
    parser.add_argument("--repeat-ms", type=int, default=300)
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--operator-engine-dir", type=Path, default=DEFAULT_OPERATOR_ENGINE)
    parser.add_argument("--profile-once", action="store_true", help="单次发射模式，用于 nsys 核对真实 kernel 名称")
    parser.add_argument(
        "--profile-path",
        choices=["all", "nk_gemm", "kn_gemm", "kn_linear_fp16"],
        default="all",
        help="配合 --profile-once 指定只发射某一条路径，便于 nsys stats 干净归因",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("立项实验需要 NVIDIA CUDA GPU")

    my_ops = load_my_ops(args.operator_engine_dir)
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | my_ops: {my_ops.__file__}")

    selected_cases = args.case if args.case else list(CASES.keys())
    if args.profile_once:
        run_profile_once(selected_cases, args.profile_path)
    else:
        run_benchmark(selected_cases, args.warmup_ms, args.repeat_ms, args.output)


if __name__ == "__main__":
    main()

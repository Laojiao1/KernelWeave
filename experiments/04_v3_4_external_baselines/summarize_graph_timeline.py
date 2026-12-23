#!/usr/bin/env python3
"""从 V3.4 已采集的 nsys SQLite 提取稳态回放，无需重新运行 GPU 基准。"""

import argparse
import csv
import sqlite3
from contextlib import closing
from itertools import groupby
from pathlib import Path
from statistics import mean, median


TARGETS = (("mlp_512", "mlp_512"), ("swiglu", "swiglu_ffn_res"), ("linear_2048", "linear_2048"))
REPLAYS = 20


def read_replays(db, variant):
	# KW 还包含 1 次 Eager、1 次验证和 10 次预热。PT 只采集计时窗口。
	with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
		nodes = conn.execute("""
			SELECT k.start, k.end, s.value, k.streamId, k.correlationId
			FROM CUPTI_ACTIVITY_KIND_KERNEL k
			LEFT JOIN StringIds s ON k.demangledName = s.id
			ORDER BY k.start
		""").fetchall()

	# 一次 cudaGraphLaunch 的节点共用关联 ID。先分组，再从末尾选取正式回放。
	groups = [list(g) for _, g in groupby(nodes, key=lambda k: k[4])]
	expected = REPLAYS + (12 if variant == "kw_v3_graph" else 0)
	if len(groups) < REPLAYS or (variant == "pt_graph" and len(groups) != REPLAYS):
		raise ValueError(f"{db}: unexpected number of launches ({len(groups)})")
	groups = groups[-REPLAYS:]
	steady = [k for group in groups for k in group]
	names = [k[2] for k in groups[0]]
	if (not all(names) or len(nodes) != expected * len(names)
			or len({g[0][4] for g in groups}) != REPLAYS
			or any([k[2] for k in g] != names for g in groups)):
		raise ValueError(f"{db}: unexpected replay count or kernel sequence")
	# 以下忙时和逐边间隔以单流串行执行为前提。
	if (len({k[3] for k in steady}) != 1 or any(k[1] <= k[0] for k in steady)
			or any(a[1] > b[0] for a, b in zip(steady, steady[1:]))):
		raise ValueError(f"{db}: expected serial, non-overlapping kernels on one stream")
	return len(nodes), groups


def stats(ns):
	return {label + "_us": f"{fn(ns) / 1000:.4f}"
			for label, fn in (("min", min), ("median", median), ("mean", mean), ("max", max))}


def summarize(db, model, variant, timelines, edges, kernels):
	count, groups = read_replays(db, variant)
	names = [k[2] for k in groups[0]]
	common = dict(tag=db.stem, model=model, variant=variant)
	busy = [sum(k[1] - k[0] for k in g) for g in groups]
	span = [g[-1][1] - g[0][0] for g in groups]
	intra = [s - b for s, b in zip(span, busy)]
	inter = [b[0][0] - a[-1][1] for a, b in zip(groups, groups[1:])]
	window = groups[-1][-1][1] - groups[0][0][0]
	timelines.append(dict(
		**common, total_kerns_captured=count, steady_replays=len(groups), ops_per_replay=len(names),
		median_busy_us=f"{median(busy) / 1000:.4f}", median_span_us=f"{median(span) / 1000:.4f}",
		median_intra_gap_us=f"{median(intra) / 1000:.4f}", median_inter_replay_gap_us=f"{median(inter) / 1000:.4f}",
		steady_window_avg_replay_us=f"{window / len(groups) / 1000:.4f}",
		steady_window_busy_pct=f"{sum(busy) / window * 100:.2f}",
	))

	# 相同核名可能出现在多个位置，保留节点序号，方便从边回查对应的 Kernel。
	for name in dict.fromkeys(names):
		indices = [i for i, n in enumerate(names) if n == name]
		times = [g[i][1] - g[i][0] for g in groups for i in indices]
		kernels.append(dict(**common, node_indices="|".join(map(str, indices)),
							instances=len(times), **stats(times), kernel=name))
	for i in range(len(names)):
		last = i == len(names) - 1
		gaps = inter if last else [g[i + 1][0] - g[i][1] for g in groups]
		edges.append(dict(**common, edge="inter" if last else "intra", src=i, dst=0 if last else i + 1,
						  samples=len(gaps), **stats(gaps)))


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--sqlite-dir", type=Path, default=Path("/tmp/kw_nsys_v3_4"))
	parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results/profile")
	args = parser.parse_args()
	timelines, edges, kernels = [], [], []
	for key, model in TARGETS:
		for variant in ("kw_v3_graph", "pt_graph"):
			db = args.sqlite_dir / f"e2e_{key}_{variant}.sqlite"
			summarize(db, model, variant, timelines, edges, kernels)

	# 六份数据库均通过校验后再写出，避免单个模型缺失时发布不完整的汇总。
	args.out_dir.mkdir(parents=True, exist_ok=True)
	for kind, rows in (("timeline_gap", timelines), ("edge_gap", edges), ("steady_kernel", kernels)):
		path = args.out_dir / f"graph_{kind}_summary.csv"
		with path.open("w", newline="", encoding="utf-8") as f:
			writer = csv.DictWriter(f, fieldnames=list(rows[0]))
			writer.writeheader()
			writer.writerows(rows)
		print(f"[profile-v3.4] {path} ({len(rows)} rows)")


if __name__ == "__main__":
	main()

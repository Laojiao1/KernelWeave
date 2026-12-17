#!/usr/bin/env python3
"""验证 kwc.py --init-seed 按 source 名称 SHA-256 派生：重排权重声明顺序与转置后原始数值完全一致。"""

import json
import pathlib
import subprocess
import sys

KW_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(KW_ROOT / "tools"))
import kwc  # noqa: E402


MLIR_ORIG = """\
module {
\tkw.weight @w1 : tensor<256x128xf16> {layout = "NK", source = "w1", transform = "none"}
\tkw.weight @b1 : tensor<256xf32> {layout = "1D", source = "b1", transform = "none"}
\tkw.weight @w2 : tensor<64x256xf16> {layout = "NK", source = "w2", transform = "none"}
\tkw.weight @b2 : tensor<64xf32> {layout = "1D", source = "b2", transform = "none"}

\tfunc.func @forward(%x: tensor<128x128xf16>) -> tensor<128x64xf32> {
\t\t%w1 = kw.get_weight @w1 : tensor<256x128xf16>
\t\t%b1 = kw.get_weight @b1 : tensor<256xf32>
\t\t%h1 = kw.matmul %x, %w1 {transpose_b = true} : (tensor<128x128xf16>, tensor<256x128xf16>) -> tensor<128x256xf32>
\t\t%h2 = kw.bias_add %h1, %b1 : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
\t\t%h3 = kw.relu %h2 : tensor<128x256xf32> -> tensor<128x256xf32>
\t\t%h3_f16 = kw.cast %h3 : tensor<128x256xf32> -> tensor<128x256xf16>
\t\t%w2 = kw.get_weight @w2 : tensor<64x256xf16>
\t\t%b2 = kw.get_weight @b2 : tensor<64xf32>
\t\t%y1 = kw.matmul %h3_f16, %w2 {transpose_b = true} : (tensor<128x256xf16>, tensor<64x256xf16>) -> tensor<128x64xf32>
\t\t%y2 = kw.bias_add %y1, %b2 : (tensor<128x64xf32>, tensor<64xf32>) -> tensor<128x64xf32>
\t\treturn %y2 : tensor<128x64xf32>
\t}
}
"""

# 刻意打乱权重顺序，且把 @w1 替换为 @w1_kn (source="w1", transform="transpose_2d")
MLIR_REORDERED = """\
module {
\tkw.weight @b1 : tensor<256xf32> {layout = "1D", source = "b1", transform = "none"}
\tkw.weight @w2 : tensor<64x256xf16> {layout = "NK", source = "w2", transform = "none"}
\tkw.weight @b2 : tensor<64xf32> {layout = "1D", source = "b2", transform = "none"}
\tkw.weight @w1_kn : tensor<128x256xf16> {layout = "KN", source = "w1", transform = "transpose_2d"}

\tfunc.func @forward(%x: tensor<128x128xf16>) -> tensor<128x64xf32> {
\t\t%w1 = kw.get_weight @w1_kn : tensor<128x256xf16>
\t\t%b1 = kw.get_weight @b1 : tensor<256xf32>
\t\t%h1 = kw.matmul %x, %w1 {transpose_b = false} : (tensor<128x128xf16>, tensor<128x256xf16>) -> tensor<128x256xf32>
\t\t%h2 = kw.bias_add %h1, %b1 : (tensor<128x256xf32>, tensor<256xf32>) -> tensor<128x256xf32>
\t\t%h3 = kw.relu %h2 : tensor<128x256xf32> -> tensor<128x256xf32>
\t\t%h3_f16 = kw.cast %h3 : tensor<128x256xf32> -> tensor<128x256xf16>
\t\t%w2 = kw.get_weight @w2 : tensor<64x256xf16>
\t\t%b2 = kw.get_weight @b2 : tensor<64xf32>
\t\t%y1 = kw.matmul %h3_f16, %w2 {transpose_b = true} : (tensor<128x256xf16>, tensor<64x256xf16>) -> tensor<128x64xf32>
\t\t%y2 = kw.bias_add %y1, %b2 : (tensor<128x64xf32>, tensor<64xf32>) -> tensor<128x64xf32>
\t\treturn %y2 : tensor<128x64xf32>
\t}
}
"""


def load_weight_slices(pkg_dir: pathlib.Path):
	manifest = json.loads((pkg_dir / "weights.json").read_text(encoding="utf-8"))
	blob = (pkg_dir / manifest["bin_file"]).read_bytes()
	slices = {}
	for entry in manifest["weights"]:
		off = entry["offset"]
		nbytes = entry["nbytes"]
		slices[entry["name"]] = blob[off:off + nbytes]
	return slices


def main() -> int:
	work = KW_ROOT / "build" / "e2e" / "v2_2_seed_stability"
	work.mkdir(parents=True, exist_ok=True)
	f_orig = work / "orig.mlir"
	f_reord = work / "reordered.mlir"
	f_orig.write_text(MLIR_ORIG, encoding="utf-8")
	f_reord.write_text(MLIR_REORDERED, encoding="utf-8")

	pkg_orig = work / "pkg_orig"
	pkg_reord = work / "pkg_reord"
	for src, dst in ((f_orig, pkg_orig), (f_reord, pkg_reord)):
		subprocess.run(
			[sys.executable, str(KW_ROOT / "tools" / "kwc.py"), str(src), "--init-seed", "1234", "--out-dir", str(dst)],
			check=True,
		)

	s1 = load_weight_slices(pkg_orig)
	s2 = load_weight_slices(pkg_reord)

	# 验证未改名的 b1/w2/b2 字节逐位一致
	for name in ("b1", "w2", "b2"):
		assert s1[name] == s2[name], f"Weight '{name}' drifted after reordering!"

	# 将 @w1_kn [128, 256] 逆转置回 [256, 128]，验证与原 @w1 字节逐位一致
	w1_restored = kwc.transpose_2d_bytes(s2["w1_kn"], 128, 256, 2)
	assert s1["w1"] == w1_restored, "Restored @w1_kn bytes do not match original @w1!"

	print("[PASS] test_kwc_seed_stability: SHA-256 source-based seed is invariant to symbol reordering & transpose_2d")
	return 0


if __name__ == "__main__":
	sys.exit(main())
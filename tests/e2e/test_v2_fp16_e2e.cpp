#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::vector<float> makeRandomF32(size_t n, uint32_t seed) {
	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
	std::vector<float> out(n);
	for (size_t i = 0; i < n; ++i)
		out[i] = dist(rng);
	return out;
}

std::vector<half> toHalfVec(const std::vector<float>& src) {
	std::vector<half> out(src.size());
	for (size_t i = 0; i < src.size(); ++i)
		out[i] = __float2half(src[i]);
	return out;
}

template <typename T>
void writeBin(const fs::path& path, const std::vector<T>& data) {
	std::ofstream ofs(path, std::ios::binary);
	if (!ofs)
		throw std::runtime_error("Failed to write: " + path.string());
	ofs.write(reinterpret_cast<const char*>(data.data()),
		static_cast<std::streamsize>(data.size() * sizeof(T)));
}

template <typename T>
std::vector<T> readBin(const fs::path& path, size_t expected_elems) {
	std::ifstream ifs(path, std::ios::binary | std::ios::ate);
	if (!ifs)
		throw std::runtime_error("Failed to read: " + path.string());
	std::streamsize bytes = ifs.tellg();
	if (static_cast<size_t>(bytes) != expected_elems * sizeof(T))
		throw std::runtime_error("Size mismatch: " + path.string());
	ifs.seekg(0, std::ios::beg);
	std::vector<T> out(expected_elems);
	ifs.read(reinterpret_cast<char*>(out.data()), bytes);
	return out;
}

void runShellOrThrow(const std::string& cmd) {
	int rc = std::system(cmd.c_str());
	if (rc != 0)
		throw std::runtime_error("Subprocess failed (rc=" + std::to_string(rc) + "): " + cmd);
}

// 严格对齐 KernelWeave V2 精度语义的独立 CPU 参考：
// FP16 X * FP16 W[N,K]^T -> FP32 累加 -> FP32 BiasAdd -> 可选 ReLU。
std::vector<float> cpuLinearFp16Ref(const std::vector<half>& x,
	const std::vector<half>& w_nk,
	const std::vector<float>& bias,
	int M, int N, int K, bool apply_relu) {
	std::vector<float> y(static_cast<size_t>(M) * N);
	for (int m = 0; m < M; ++m) {
		for (int n = 0; n < N; ++n) {
			double acc = 0.0;
			for (int k = 0; k < K; ++k) {
				acc += static_cast<double>(__half2float(x[static_cast<size_t>(m) * K + k])) *
					static_cast<double>(__half2float(w_nk[static_cast<size_t>(n) * K + k]));
			}
			float val = static_cast<float>(acc) + bias[n];
			if (apply_relu)
				val = val > 0.0f ? val : 0.0f;
			y[static_cast<size_t>(m) * N + n] = val;
		}
	}
	return y;
}

void verifyF32(const std::string& label, const std::vector<float>& gpu_out,
	const std::vector<float>& ref_out, float tol) {
	float max_abs = 0.0f;
	size_t worst_idx = 0;
	for (size_t i = 0; i < ref_out.size(); ++i) {
		if (!std::isfinite(gpu_out[i]) || !std::isfinite(ref_out[i])) {
			std::fprintf(stderr, "[FAIL] %-30s non-finite at idx=%zu (gpu=%f, ref=%f)\n",
				label.c_str(), i, gpu_out[i], ref_out[i]);
			throw std::runtime_error("Non-finite output in " + label);
		}
		float diff = std::fabs(gpu_out[i] - ref_out[i]);
		if (diff > max_abs) {
			max_abs = diff;
			worst_idx = i;
		}
	}
	if (max_abs > tol) {
		std::fprintf(stderr, "[FAIL] %-30s max_abs_err=%.3e (idx=%zu, gpu=%.6f, ref=%.6f, tol=%.1e)\n",
			label.c_str(), max_abs, worst_idx, gpu_out[worst_idx], ref_out[worst_idx], tol);
		throw std::runtime_error("Numerical mismatch in " + label);
	}
	std::printf("[PASS] %-30s max_abs_err=%.3e (tol=%.1e, elems=%zu)\n",
		label.c_str(), max_abs, tol, ref_out.size());
}

void runFp16MlpPairCase(const fs::path& kw_root) {
	const int M = 128, K = 128, H = 256, N = 64;
	fs::path base_dir = kw_root / "build" / "e2e" / "v2_1_fp16_mlp";
	fs::path raw_dir = base_dir / "raw_fp16";
	fs::create_directories(raw_dir);

	// 统一生成一份原始数据，供 NK 与 KN 两套模型共用（确保权重完全同源）。
	auto x = toHalfVec(makeRandomF32(M * K, 501));
	auto w1 = toHalfVec(makeRandomF32(H * K, 502));
	auto b1 = makeRandomF32(H, 503);
	auto w2 = toHalfVec(makeRandomF32(N * H, 504));
	auto b2 = makeRandomF32(N, 505);

	writeBin(raw_dir / "x.bin", x);
	writeBin(raw_dir / "w1.bin", w1);
	writeBin(raw_dir / "b1.bin", b1);
	writeBin(raw_dir / "w2.bin", w2);
	writeBin(raw_dir / "b2.bin", b2);

	// 严格复现层间显式 kw.cast (FP32 -> FP16) 舍入点。
	auto h3_f32 = cpuLinearFp16Ref(x, w1, b1, M, H, K, /*apply_relu=*/true);
	auto h3_f16 = toHalfVec(h3_f32);
	auto ref_y = cpuLinearFp16Ref(h3_f16, w2, b2, M, N, H, /*apply_relu=*/false);

	auto compile_and_run = [&](const std::string& model_name) -> std::vector<float> {
		fs::path pkg_dir = base_dir / (model_name + "_pkg");
		fs::path out_bin = base_dir / (model_name + "_out.bin");
		std::string compile_cmd =
			"python3 \"" + (kw_root / "tools" / "kwc.py").string() + "\" "
			"\"" + (kw_root / "examples" / (model_name + ".mlir")).string() + "\" "
			"--weights-dir \"" + raw_dir.string() + "\" "
			"--out-dir \"" + pkg_dir.string() + "\"";
		runShellOrThrow(compile_cmd);

		std::string run_cmd =
			"\"" + (kw_root / "build" / "runtime" / "kw-run").string() + "\" "
			"--model-dir \"" + pkg_dir.string() + "\" "
			"--input \"" + (raw_dir / "x.bin").string() + "\" "
			"--output \"" + out_bin.string() + "\" "
			"--warmup 10 --iters 50";
		runShellOrThrow(run_cmd);
		return readBin<float>(out_bin, static_cast<size_t>(M) * N);
	};

	auto gpu_nk = compile_and_run("04_mlp_2layer_fp16_nk");
	auto gpu_kn = compile_and_run("05_mlp_2layer_fp16_kn");

	verifyF32("04_mlp_2layer_fp16_nk vs ref", gpu_nk, ref_y, 2e-3f);
	verifyF32("05_mlp_2layer_fp16_kn vs ref", gpu_kn, ref_y, 2e-3f);
	verifyF32("fp16_kn vs fp16_nk cross", gpu_kn, gpu_nk, 2e-3f);
}

void runCastTerminalCases(const fs::path& kw_root) {
	const int M = 16, N = 32;
	fs::path base_dir = kw_root / "build" / "e2e" / "v2_1_cast_terminal";
	fs::create_directories(base_dir);

	auto x = makeRandomF32(M * N, 601);
	fs::path x_path = base_dir / "x.bin";
	writeBin(x_path, x);

	// 1. 测试 f32 -> f16 -> return（Cast 直写输出缓冲）
	fs::path mlir_f16 = base_dir / "cast_f32_to_f16.mlir";
	{
		std::ofstream ofs(mlir_f16);
		ofs << "module {\n"
			   "\tfunc.func @forward(%x: tensor<16x32xf32>) -> tensor<16x32xf16> {\n"
			   "\t\t%y = kw.cast %x : tensor<16x32xf32> -> tensor<16x32xf16>\n"
			   "\t\treturn %y : tensor<16x32xf16>\n"
			   "\t}\n"
			   "}\n";
	}
	fs::path pkg_f16 = base_dir / "pkg_f16";
	fs::path out_f16 = base_dir / "out_f16.bin";
	runShellOrThrow("python3 \"" + (kw_root / "tools" / "kwc.py").string() + "\" \"" +
		mlir_f16.string() + "\" --out-dir \"" + pkg_f16.string() + "\"");
	runShellOrThrow("\"" + (kw_root / "build" / "runtime" / "kw-run").string() + "\" --model-dir \"" +
		pkg_f16.string() + "\" --input \"" + x_path.string() + "\" --output \"" +
		out_f16.string() + "\" --warmup 2 --iters 5");
	auto gpu_f16 = readBin<half>(out_f16, M * N);
	auto ref_f16 = toHalfVec(x);
	for (size_t i = 0; i < ref_f16.size(); ++i) {
		if (__half2float(gpu_f16[i]) != __half2float(ref_f16[i]))
			throw std::runtime_error("cast_f32_to_f16 mismatch at idx " + std::to_string(i));
	}
	std::printf("[PASS] %-30s exact match (elems=%d)\n", "cast_f32_to_f16_return", M * N);

	// 2. 测试 f32 -> f32 -> return（恒等 Cast 消除后由 ReturnOpLowering 自动补 D2D 拷贝）
	fs::path mlir_id = base_dir / "cast_identity.mlir";
	{
		std::ofstream ofs(mlir_id);
		ofs << "module {\n"
			   "\tfunc.func @forward(%x: tensor<16x32xf32>) -> tensor<16x32xf32> {\n"
			   "\t\t%y = kw.cast %x : tensor<16x32xf32> -> tensor<16x32xf32>\n"
			   "\t\treturn %y : tensor<16x32xf32>\n"
			   "\t}\n"
			   "}\n";
	}
	fs::path pkg_id = base_dir / "pkg_id";
	fs::path out_id = base_dir / "out_id.bin";
	runShellOrThrow("python3 \"" + (kw_root / "tools" / "kwc.py").string() + "\" \"" +
		mlir_id.string() + "\" --out-dir \"" + pkg_id.string() + "\"");
	runShellOrThrow("\"" + (kw_root / "build" / "runtime" / "kw-run").string() + "\" --model-dir \"" +
		pkg_id.string() + "\" --input \"" + x_path.string() + "\" --output \"" +
		out_id.string() + "\" --warmup 2 --iters 5");
	auto gpu_id = readBin<float>(out_id, M * N);
	verifyF32("cast_identity_f32_return", gpu_id, x, 0.0f);
}

std::string readText(const fs::path& path) {
	std::ifstream ifs(path);
	if (!ifs)
		throw std::runtime_error("Failed to open text file: " + path.string());
	return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

void assertContains(const std::string& haystack, const std::string& needle, const std::string& ctx) {
	if (haystack.find(needle) == std::string::npos) {
		throw std::runtime_error("Expected substring '" + needle + "' not found in " + ctx);
	}
}

void assertNotContains(const std::string& haystack, const std::string& needle, const std::string& ctx) {
	if (haystack.find(needle) != std::string::npos) {
		throw std::runtime_error("Unexpected substring '" + needle + "' found in " + ctx);
	}
}

size_t countSubstr(const std::string& haystack, const std::string& needle) {
	size_t count = 0;
	size_t pos = 0;
	while ((pos = haystack.find(needle, pos)) != std::string::npos) {
		++count;
		pos += needle.size();
	}
	return count;
}

// V2.2 验证 1：同一份 04_mlp_2layer_fp16_nk.mlir 与同一份原始权重，仅切换 --no-prepack vs --prepack
void runAutoPrepackMlpCase(const fs::path& kw_root) {
	const int M = 128, K = 128, H = 256, N = 64;
	fs::path base_dir = kw_root / "build" / "e2e" / "v2_2_auto_prepack_mlp";
	fs::path raw_dir = base_dir / "raw_fp16";
	fs::create_directories(raw_dir);

	auto x = toHalfVec(makeRandomF32(M * K, 701));
	auto w1 = toHalfVec(makeRandomF32(H * K, 702));
	auto b1 = makeRandomF32(H, 703);
	auto w2 = toHalfVec(makeRandomF32(N * H, 704));
	auto b2 = makeRandomF32(N, 705);
	writeBin(raw_dir / "x.bin", x);
	writeBin(raw_dir / "w1.bin", w1);
	writeBin(raw_dir / "b1.bin", b1);
	writeBin(raw_dir / "w2.bin", w2);
	writeBin(raw_dir / "b2.bin", b2);

	auto h3_f32 = cpuLinearFp16Ref(x, w1, b1, M, H, K, /*apply_relu=*/true);
	auto ref_y = cpuLinearFp16Ref(toHalfVec(h3_f32), w2, b2, M, N, H, /*apply_relu=*/false);

	auto compile_and_run = [&](const std::string& tag, const std::string& extra_flags) -> std::vector<float> {
		fs::path pkg_dir = base_dir / (tag + "_pkg");
		fs::path ir_dir = base_dir / (tag + "_ir");
		fs::path out_bin = base_dir / (tag + "_out.bin");
		std::string compile_cmd =
			"python3 \"" + (kw_root / "tools" / "kwc.py").string() + "\" "
			"\"" + (kw_root / "examples" / "04_mlp_2layer_fp16_nk.mlir").string() + "\" "
			"--weights-dir \"" + raw_dir.string() + "\" "
			"--out-dir \"" + pkg_dir.string() + "\" "
			"--dump-ir-dir \"" + ir_dir.string() + "\" " + extra_flags;
		runShellOrThrow(compile_cmd);

		std::string kw_ir = readText(ir_dir / "04_mlp_2layer_fp16_nk.kw.mlir");
		if (extra_flags.find("--prepack") != std::string::npos) {
			assertContains(kw_ir, "@w1_kn", tag + " kw.mlir");
			assertContains(kw_ir, "@w2_kn", tag + " kw.mlir");
			assertContains(kw_ir, "candidate = \"wmma_64_aligned\"", tag + " kw.mlir");
		} else {
			assertContains(kw_ir, "candidate = \"tiled\"", tag + " kw.mlir");
		}

		std::string run_cmd =
			"\"" + (kw_root / "build" / "runtime" / "kw-run").string() + "\" "
			"--model-dir \"" + pkg_dir.string() + "\" "
			"--input \"" + (raw_dir / "x.bin").string() + "\" "
			"--output \"" + out_bin.string() + "\" "
			"--warmup 10 --iters 50";
		runShellOrThrow(run_cmd);
		return readBin<float>(out_bin, static_cast<size_t>(M) * N);
	};

	auto gpu_off = compile_and_run("prepack_off", "--no-prepack");
	auto gpu_on = compile_and_run("prepack_on", "--prepack");

	verifyF32("v2_2_mlp_prepack_off vs ref", gpu_off, ref_y, 2e-3f);
	verifyF32("v2_2_mlp_prepack_on vs ref", gpu_on, ref_y, 2e-3f);
	verifyF32("v2_2_mlp_on vs off cross", gpu_on, gpu_off, 2e-3f);
}

// V2.2 验证 2：奇数尾块 MLP（第 1 层 1.25M 自动预打包进 wmma_64_general，第 2 层 0.64M 自动跳过走 tiled）
void runAutoPrepackOddMlpCase(const fs::path& kw_root) {
	const int M = 37, K = 131, H = 259, N = 67;
	fs::path base_dir = kw_root / "build" / "e2e" / "v2_2_auto_prepack_odd";
	fs::path raw_dir = base_dir / "raw_fp16";
	fs::create_directories(raw_dir);

	auto x = toHalfVec(makeRandomF32(M * K, 801));
	auto w1 = toHalfVec(makeRandomF32(H * K, 802));
	auto b1 = makeRandomF32(H, 803);
	auto w2 = toHalfVec(makeRandomF32(N * H, 804));
	auto b2 = makeRandomF32(N, 805);
	writeBin(raw_dir / "x.bin", x);
	writeBin(raw_dir / "w1.bin", w1);
	writeBin(raw_dir / "b1.bin", b1);
	writeBin(raw_dir / "w2.bin", w2);
	writeBin(raw_dir / "b2.bin", b2);

	auto h3_f32 = cpuLinearFp16Ref(x, w1, b1, M, H, K, /*apply_relu=*/true);
	auto ref_y = cpuLinearFp16Ref(toHalfVec(h3_f32), w2, b2, M, N, H, /*apply_relu=*/false);

	fs::path pkg_dir = base_dir / "prepack_on_pkg";
	fs::path ir_dir = base_dir / "prepack_on_ir";
	fs::path out_bin = base_dir / "prepack_on_out.bin";

	runShellOrThrow(
		"python3 \"" + (kw_root / "tools" / "kwc.py").string() + "\" "
		"\"" + (kw_root / "examples" / "06_mlp_2layer_odd_fp16_nk.mlir").string() + "\" "
		"--weights-dir \"" + raw_dir.string() + "\" "
		"--out-dir \"" + pkg_dir.string() + "\" "
		"--dump-ir-dir \"" + ir_dir.string() + "\" --prepack --gemm-policy=work");

	// 校验同模型混合决策：第 1 层 @w1_kn + wmma_64_general，第 2 层保留 @w2 + tiled。
	std::string kw_ir = readText(ir_dir / "06_mlp_2layer_odd_fp16_nk.kw.mlir");
	assertContains(kw_ir, "@w1_kn", "odd_mlp kw.mlir");
	assertContains(kw_ir, "candidate = \"wmma_64_general\"", "odd_mlp kw.mlir");
	assertContains(kw_ir, "kw.weight @w2 :", "odd_mlp kw.mlir");
	assertContains(kw_ir, "candidate = \"tiled\"", "odd_mlp kw.mlir");

	runShellOrThrow(
		"\"" + (kw_root / "build" / "runtime" / "kw-run").string() + "\" "
		"--model-dir \"" + pkg_dir.string() + "\" "
		"--input \"" + (raw_dir / "x.bin").string() + "\" "
		"--output \"" + out_bin.string() + "\" "
		"--warmup 10 --iters 50");

	auto gpu_y = readBin<float>(out_bin, static_cast<size_t>(M) * N);
	verifyF32("v2_2_odd_mlp_mixed vs ref", gpu_y, ref_y, 2e-3f);
}

// V2.3 验证：固定同一份 FP16 原始权重与 --prepack，仅切换 --no-fuse-bias-relu vs --fuse-bias-relu，
// 核对 .kw_rt.mlir 中 alloc/dealloc 次数由 5 降为 4，并验证真卡输出逐位一致（max_abs_err == 0）。
void runFuseBiasReluMlpCase(const fs::path& kw_root) {
	const int M = 128, K = 128, H = 256, N = 64;
	fs::path base_dir = kw_root / "build" / "e2e" / "v2_3_fuse_bias_relu_mlp";
	fs::path raw_dir = base_dir / "raw_fp16";
	fs::create_directories(raw_dir);

	auto x = toHalfVec(makeRandomF32(M * K, 901));
	auto w1 = toHalfVec(makeRandomF32(H * K, 902));
	auto b1 = makeRandomF32(H, 903);
	auto w2 = toHalfVec(makeRandomF32(N * H, 904));
	auto b2 = makeRandomF32(N, 905);
	writeBin(raw_dir / "x.bin", x);
	writeBin(raw_dir / "w1.bin", w1);
	writeBin(raw_dir / "b1.bin", b1);
	writeBin(raw_dir / "w2.bin", w2);
	writeBin(raw_dir / "b2.bin", b2);

	auto h3_f32 = cpuLinearFp16Ref(x, w1, b1, M, H, K, /*apply_relu=*/true);
	auto ref_y = cpuLinearFp16Ref(toHalfVec(h3_f32), w2, b2, M, N, H, /*apply_relu=*/false);

	auto compile_and_run = [&](const std::string& tag, bool enable_fuse) -> std::vector<float> {
		fs::path pkg_dir = base_dir / (tag + "_pkg");
		fs::path ir_dir = base_dir / (tag + "_ir");
		fs::path out_bin = base_dir / (tag + "_out.bin");
		std::string fuse_flag = enable_fuse ? "--fuse-bias-relu" : "--no-fuse-bias-relu";
		runShellOrThrow(
			"python3 \"" + (kw_root / "tools" / "kwc.py").string() + "\" "
			"\"" + (kw_root / "examples" / "04_mlp_2layer_fp16_nk.mlir").string() + "\" "
			"--weights-dir \"" + raw_dir.string() + "\" "
			"--out-dir \"" + pkg_dir.string() + "\" "
			"--dump-ir-dir \"" + ir_dir.string() + "\" --prepack " + fuse_flag);

		std::string rt_ir = readText(ir_dir / "04_mlp_2layer_fp16_nk.kw_rt.mlir");
		const size_t n_alloc = countSubstr(rt_ir, "kw_rt.alloc");
		const size_t n_dealloc = countSubstr(rt_ir, "kw_rt.dealloc");
		if (enable_fuse) {
			assertContains(rt_ir, "kw_rt.bias_relu", tag + " kw_rt.mlir");
			assertContains(rt_ir, "kw_rt.cast", tag + " kw_rt.mlir");
			assertNotContains(rt_ir, "kw_rt.relu", tag + " kw_rt.mlir");
			if (n_alloc != 4 || n_dealloc != 4) {
				throw std::runtime_error(tag + ": expected 4 alloc/dealloc, got " +
					std::to_string(n_alloc) + "/" + std::to_string(n_dealloc));
			}
		} else {
			assertContains(rt_ir, "kw_rt.bias_add", tag + " kw_rt.mlir");
			assertContains(rt_ir, "kw_rt.relu", tag + " kw_rt.mlir");
			assertNotContains(rt_ir, "kw_rt.bias_relu", tag + " kw_rt.mlir");
			if (n_alloc != 5 || n_dealloc != 5) {
				throw std::runtime_error(tag + ": expected 5 alloc/dealloc, got " +
					std::to_string(n_alloc) + "/" + std::to_string(n_dealloc));
			}
		}

		runShellOrThrow(
			"\"" + (kw_root / "build" / "runtime" / "kw-run").string() + "\" "
			"--model-dir \"" + pkg_dir.string() + "\" "
			"--input \"" + (raw_dir / "x.bin").string() + "\" "
			"--output \"" + out_bin.string() + "\" "
			"--warmup 10 --iters 50");
		return readBin<float>(out_bin, static_cast<size_t>(M) * N);
	};

	auto gpu_off = compile_and_run("fuse_off", false);
	auto gpu_on = compile_and_run("fuse_on", true);

	verifyF32("v2_3_mlp_fuse_on vs ref", gpu_on, ref_y, 2e-3f);
	// 两组共用完全相同的预打包 WMMA GEMM 与严格等价的 FP32 融合公式，要求真卡输出逐位一致。
	verifyF32("v2_3_mlp_fuse_on vs off", gpu_on, gpu_off, 0.0f);
}

}  // namespace

int main() {
	try {
		fs::path kw_root(KW_ROOT_DIR);
		runFp16MlpPairCase(kw_root);
		runCastTerminalCases(kw_root);
		runAutoPrepackMlpCase(kw_root);
		runAutoPrepackOddMlpCase(kw_root);
		runFuseBiasReluMlpCase(kw_root);
		std::printf("All KernelWeave V2 FP16 E2E GPU AOT tests passed!\n");
		return 0;
	} catch (const std::exception& ex) {
		std::cerr << "[test_v2_fp16_e2e] FATAL: " << ex.what() << "\n";
		return 1;
	}
}
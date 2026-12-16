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

std::vector<float> makeRandomTensor(size_t n, uint32_t seed) {
	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
	std::vector<float> out(n);
	for (size_t i = 0; i < n; ++i) {
		out[i] = dist(rng);
	}
	return out;
}

void writeFloatBin(const fs::path& path, const std::vector<float>& data) {
	std::ofstream ofs(path, std::ios::binary);
	if (!ofs) {
		throw std::runtime_error("Failed to write binary file: " + path.string());
	}
	ofs.write(reinterpret_cast<const char*>(data.data()),
	          static_cast<std::streamsize>(data.size() * sizeof(float)));
}

std::vector<float> readFloatBin(const fs::path& path, size_t expected_elems) {
	std::ifstream ifs(path, std::ios::binary | std::ios::ate);
	if (!ifs) {
		throw std::runtime_error("Failed to read binary file: " + path.string());
	}
	std::streamsize bytes = ifs.tellg();
	if (static_cast<size_t>(bytes) != expected_elems * sizeof(float)) {
		throw std::runtime_error("Output byte size mismatch: " + path.string());
	}
	ifs.seekg(0, std::ios::beg);
	std::vector<float> out(expected_elems);
	ifs.read(reinterpret_cast<char*>(out.data()), bytes);
	return out;
}

// 独立 CPU double 精度参考：Y[M, N] = X[M, K] * W[N, K]^T + bias[N]（可选 ReLU）。
std::vector<float> cpuLinearRef(
	const std::vector<float>& x,
	const std::vector<float>& w_nk,
	const std::vector<float>& bias,
	int M, int N, int K,
	bool apply_relu) {
	std::vector<float> y(static_cast<size_t>(M) * N);
	for (int m = 0; m < M; ++m) {
		for (int n = 0; n < N; ++n) {
			double acc = static_cast<double>(bias[n]);
			for (int k = 0; k < K; ++k) {
				acc += static_cast<double>(x[m * K + k]) *
				       static_cast<double>(w_nk[n * K + k]);
			}
			if (apply_relu && acc < 0.0) {
				acc = 0.0;
			}
			y[m * N + n] = static_cast<float>(acc);
		}
	}
	return y;
}

void runShellOrThrow(const std::string& cmd) {
	int rc = std::system(cmd.c_str());
	if (rc != 0) {
		throw std::runtime_error("Subprocess failed (rc=" + std::to_string(rc) + "): " + cmd);
	}
}

void verifyAndPrint(
	const std::string& case_name,
	const std::vector<float>& gpu_out,
	const std::vector<float>& ref_out,
	float tol) {
	float max_abs = 0.0f;
	size_t worst_idx = 0;
	for (size_t i = 0; i < ref_out.size(); ++i) {
		// 防止 NaN 元素被静默处理
		if (!std::isfinite(gpu_out[i]) || !std::isfinite(ref_out[i])) {
			std::fprintf(stderr,
				"[FAIL] %-26s non-finite value at idx=%zu (gpu=%f, ref=%f)\n",
				case_name.c_str(), i, gpu_out[i], ref_out[i]);
			throw std::runtime_error("Non-finite value in E2E case: " + case_name);
		}
		float diff = std::fabs(gpu_out[i] - ref_out[i]);
		if (diff > max_abs) {
			max_abs = diff;
			worst_idx = i;
		}
	}
	if (max_abs > tol || std::isnan(max_abs)) {
		std::fprintf(stderr,
		             "[FAIL] %-26s max_abs_err=%.3e (idx=%zu, gpu=%.6f, ref=%.6f, tol=%.1e)\n",
		             case_name.c_str(), max_abs, worst_idx,
		             gpu_out[worst_idx], ref_out[worst_idx], tol);
		throw std::runtime_error("Numerical mismatch in E2E case: " + case_name);
	}
	std::printf("[PASS] %-26s max_abs_err=%.3e (tol=%.1e, elems=%zu)\n",
	            case_name.c_str(), max_abs, tol, ref_out.size());
}

void runSingleLinearCase(const fs::path& kw_root) {
	const std::string name = "01_single_linear_fp32";
	const int M = 128, K = 128, N = 256;

	fs::path work_dir = kw_root / "build" / "e2e" / name;
	fs::path raw_dir = work_dir / "raw";
	fs::path pkg_dir = work_dir / "pkg";
	fs::create_directories(raw_dir);

	auto x = makeRandomTensor(M * K, 101);
	auto w1 = makeRandomTensor(N * K, 102);
	auto b1 = makeRandomTensor(N, 103);
	writeFloatBin(raw_dir / "x.bin", x);
	writeFloatBin(raw_dir / "w1.bin", w1);
	writeFloatBin(raw_dir / "b1.bin", b1);

	auto ref_y = cpuLinearRef(x, w1, b1, M, N, K, /*apply_relu=*/false);

	// 1. 离线 AOT 编译：.mlir + raw weights -> model.so + weights.bin + weights.json
	std::string compile_cmd =
		"python3 \"" + (kw_root / "tools" / "kwc.py").string() + "\" "
		"\"" + (kw_root / "examples" / (name + ".mlir")).string() + "\" "
		"--weights-dir \"" + raw_dir.string() + "\" "
		"--out-dir \"" + pkg_dir.string() + "\"";
	runShellOrThrow(compile_cmd);

	// 2. 启动全新纯 C++ 子进程 kw-run 加载 model.so 并在 GPU 上执行
	fs::path gpu_out_path = work_dir / "gpu_out.bin";
	std::string run_cmd =
		"\"" + (kw_root / "build" / "runtime" / "kw-run").string() + "\" "
		"--model-dir \"" + pkg_dir.string() + "\" "
		"--input \"" + (raw_dir / "x.bin").string() + "\" "
		"--output \"" + gpu_out_path.string() + "\" "
		"--warmup 5 --iters 20";
	runShellOrThrow(run_cmd);

	// 3. 逐元素误差验收
	auto gpu_y = readFloatBin(gpu_out_path, static_cast<size_t>(M) * N);
	verifyAndPrint(name + " (128x128->256)", gpu_y, ref_y, 1e-4f);
}

void runTwoLayerMlpCase(
	const fs::path& kw_root,
	const std::string& name,
	int M, int K, int H, int N,
	uint32_t seed_base) {
	fs::path work_dir = kw_root / "build" / "e2e" / name;
	fs::path raw_dir = work_dir / "raw";
	fs::path pkg_dir = work_dir / "pkg";
	fs::create_directories(raw_dir);

	auto x = makeRandomTensor(M * K, seed_base + 1);
	auto w1 = makeRandomTensor(H * K, seed_base + 2);
	auto b1 = makeRandomTensor(H, seed_base + 3);
	auto w2 = makeRandomTensor(N * H, seed_base + 4);
	auto b2 = makeRandomTensor(N, seed_base + 5);
	writeFloatBin(raw_dir / "x.bin", x);
	writeFloatBin(raw_dir / "w1.bin", w1);
	writeFloatBin(raw_dir / "b1.bin", b1);
	writeFloatBin(raw_dir / "w2.bin", w2);
	writeFloatBin(raw_dir / "b2.bin", b2);

	auto h_ref = cpuLinearRef(x, w1, b1, M, H, K, /*apply_relu=*/true);
	auto y_ref = cpuLinearRef(h_ref, w2, b2, M, N, H, /*apply_relu=*/false);

	std::string compile_cmd =
		"python3 \"" + (kw_root / "tools" / "kwc.py").string() + "\" "
		"\"" + (kw_root / "examples" / (name + ".mlir")).string() + "\" "
		"--weights-dir \"" + raw_dir.string() + "\" "
		"--out-dir \"" + pkg_dir.string() + "\"";
	runShellOrThrow(compile_cmd);

	fs::path gpu_out_path = work_dir / "gpu_out.bin";
	std::string run_cmd =
		"\"" + (kw_root / "build" / "runtime" / "kw-run").string() + "\" "
		"--model-dir \"" + pkg_dir.string() + "\" "
		"--input \"" + (raw_dir / "x.bin").string() + "\" "
		"--output \"" + gpu_out_path.string() + "\" "
		"--warmup 5 --iters 20";
	runShellOrThrow(run_cmd);

	auto gpu_y = readFloatBin(gpu_out_path, static_cast<size_t>(M) * N);
	std::string label = name + " (" + std::to_string(M) + "x" + std::to_string(K) +
	                    "->" + std::to_string(H) + "->" + std::to_string(N) + ")";
	verifyAndPrint(label, gpu_y, y_ref, 1e-4f);
}

}  // namespace

int main() {
	try {
		fs::path kw_root(KW_ROOT_DIR);
		runSingleLinearCase(kw_root);
		runTwoLayerMlpCase(kw_root, "02_mlp_2layer_fp32", 128, 128, 256, 64, 200);
		runTwoLayerMlpCase(kw_root, "03_mlp_2layer_odd_fp32", 37, 131, 259, 67, 300);
		std::printf("All KernelWeave V1.4 E2E GPU AOT tests passed!\n");
		return 0;
	} catch (const std::exception& ex) {
		std::cerr << "[test_v1_e2e] FATAL: " << ex.what() << "\n";
		return 1;
	}
}
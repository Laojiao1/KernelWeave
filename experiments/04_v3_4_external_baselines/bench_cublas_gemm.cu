#include "KernelWeave/Common/ABI.h"
#include "KernelWeave/Common/GemmDispatchPolicy.h"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr size_t kCublasWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
constexpr int kRepeats = 10;       // 5 条路径循环轮换 10 轮，每条路径在每个位置恰好出现 2 次。
constexpr int kInnerRounds = 7;
constexpr double kTieAbsUs = 0.3;  // 沿用 V3.3 工程平局容差：max(0.3 us, 3% * min(a, b))。
constexpr double kTieRel = 0.03;
constexpr int kStableMinWins = 8;  // 预注册工程稳定性阈值：10 轮中同向明确胜出 >= 8 轮。

enum PathId {
	PATH_KW_KN = 0,
	PATH_CUBLAS_KN = 1,
	PATH_CUBLAS_NK = 2,
	PATH_CUBLASLT_KN = 3,
	PATH_CUBLASLT_NK = 4,
	PATH_COUNT = 5,
};

const char* kPathNames[PATH_COUNT] = {
	"kw_kn",
	"cublas_kn",
	"cublas_nk",
	"cublaslt_kn",
	"cublaslt_nk",
};

struct ShapeSpec {
	const char* name;
	int M;
	int N;
	int K;
	int warmup;
	int iters;
};

// 覆盖 V2/V3 全部代表性尺寸：小矩阵、双维奇数尾块、中大整除矩阵及解码窄矩阵。
const ShapeSpec kShapes[] = {
	{"mlp_small_l1", 128,  256,  128, 50, 200},
	{"mlp_odd_l1",    37,  259,  131, 50, 200},
	{"mlp_512_l1",   512,  512,  512, 30, 120},
	{"linear_2048", 2048, 2048, 2048, 10,  40},
	{"decode_m1",      1, 4096, 4096, 20,  80},
	{"decode_m4",      4, 1025, 1024, 30, 120},
	{"decode_m16",    16, 4096, 4096, 20,  80},
};

void checkCuda(cudaError_t err, const char* expr) {
	if (err != cudaSuccess) {
		std::fprintf(stderr, "CUDA FAIL (%s): %s\n", expr, cudaGetErrorString(err));
		std::exit(1);
	}
}

void checkCublas(cublasStatus_t st, const char* expr) {
	if (st != CUBLAS_STATUS_SUCCESS) {
		std::fprintf(stderr, "cuBLAS FAIL (%s): status=%d\n", expr, static_cast<int>(st));
		std::exit(1);
	}
}

void checkKw(int32_t st, const char* expr) {
	if (st != KW_OK) {
		std::fprintf(stderr, "KernelWeave FAIL (%s): status=%d\n", expr, st);
		std::exit(1);
	}
}

KwTensorDesc make2DDesc(void* ptr, int64_t r, int64_t c, KwDType dtype) {
	KwTensorDesc d{};
	d.data = ptr;
	d.rank = 2;
	d.dtype = dtype;
	d.sizes[0] = r;
	d.sizes[1] = c;
	d.strides[0] = c;
	d.strides[1] = 1;
	return d;
}

double computeMedian(std::vector<double> vals) {
	std::sort(vals.begin(), vals.end());
	const size_t n = vals.size();
	if (n == 0)
		return 0.0;
	if (n % 2 == 1)
		return vals[n / 2];
	return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

double computeMin(const std::vector<double>& vals) {
	if (vals.empty())
		return 0.0;
	return *std::min_element(vals.begin(), vals.end());
}

double computeMax(const std::vector<double>& vals) {
	if (vals.empty())
		return 0.0;
	return *std::max_element(vals.begin(), vals.end());
}

double computeTflops(int64_t M, int64_t N, int64_t K, double us) {
	if (us <= 0.0)
		return 0.0;
	const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
	return (flops / (us * 1e-6)) / 1e12;
}

void countPairedWlt(
	const std::vector<double>& a,
	const std::vector<double>& b,
	int& wins,
	int& losses,
	int& ties) {
	wins = 0;
	losses = 0;
	ties = 0;
	const size_t n = std::min(a.size(), b.size());
	for (size_t i = 0; i < n; ++i) {
		const double tol = std::max(kTieAbsUs, kTieRel * std::min(a[i], b[i]));
		if (std::fabs(a[i] - b[i]) <= tol) {
			++ties;
		} else if (a[i] < b[i]) {
			++wins;
		} else {
			++losses;
		}
	}
}

struct CublasLtPlan {
	cublasLtMatmulDesc_t op_desc = nullptr;
	cublasLtMatrixLayout_t a_desc = nullptr;
	cublasLtMatrixLayout_t b_desc = nullptr;
	cublasLtMatrixLayout_t c_desc = nullptr;
	cublasLtMatmulPreference_t pref = nullptr;
	cublasLtMatmulAlgo_t algo{};
	size_t workspace_size = 0;

	void init(cublasLtHandle_t lt, int M, int N, int K, bool trans_w_nk, cudaDataType_t out_type) {
		const cublasOperation_t trans_a = trans_w_nk ? CUBLAS_OP_T : CUBLAS_OP_N;
		const cublasOperation_t trans_b = CUBLAS_OP_N;
		checkCublas(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "lt desc create");
		checkCublas(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)), "lt transa");
		checkCublas(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)), "lt transb");

		// 行主序 C[M,N]=A[M,K]*B 转化为列主序等价式 C^T[N,M]=op(B^T)*A^T[K,M]。
		// Layout 记录未转置时的列主序存储维度：KN 为 [N,K] ld=N，NK 为 [K,N] ld=K。
		if (trans_w_nk) {
			checkCublas(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16F, K, N, K), "lt layout a_nk");
		} else {
			checkCublas(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16F, N, K, N), "lt layout a_kn");
		}
		checkCublas(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16F, K, M, K), "lt layout b");
		checkCublas(cublasLtMatrixLayoutCreate(&c_desc, out_type, N, M, N), "lt layout c");

		checkCublas(cublasLtMatmulPreferenceCreate(&pref), "lt pref create");
		const size_t max_ws = kCublasWorkspaceBytes;
		checkCublas(cublasLtMatmulPreferenceSetAttribute(
			pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)), "lt pref ws");

		// 启发式查询上限设为 1（仅取默认首推候选），不执行多算法搜索/自动调优。
		cublasLtMatmulHeuristicResult_t heur{};
		int returned = 0;
		checkCublas(cublasLtMatmulAlgoGetHeuristic(
			lt, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned), "lt heuristic");
		if (returned <= 0) {
			std::fprintf(stderr, "cuBLASLt returned no heuristic algo for (%d,%d,%d) nk=%d\n",
				M, N, K, trans_w_nk ? 1 : 0);
			std::exit(1);
		}
		algo = heur.algo;
		workspace_size = heur.workspaceSize;
	}

	void destroy() {
		if (pref) cublasLtMatmulPreferenceDestroy(pref);
		if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
		if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
		if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
		if (op_desc) cublasLtMatmulDescDestroy(op_desc);
		pref = nullptr;
		c_desc = b_desc = a_desc = nullptr;
		op_desc = nullptr;
	}
};

struct RunCtx {
	const ShapeSpec* spec;
	bool fp16_out;
	KwGemmCandidate kw_cand;
	cublasHandle_t cublas;
	cublasLtHandle_t lt;
	CublasLtPlan lt_kn;
	CublasLtPlan lt_nk;
	void* d_x;
	void* d_w_kn;
	void* d_w_nk;
	void* d_out;
	void* d_kw_f32_tmp;
	void* d_ws;
	cudaStream_t stream;
};

void launchPath(const RunCtx& ctx, PathId path) {
	const int M = ctx.spec->M;
	const int N = ctx.spec->N;
	const int K = ctx.spec->K;
	const cudaDataType_t out_type = ctx.fp16_out ? CUDA_R_16F : CUDA_R_32F;
	const float alpha = 1.0f;
	const float beta = 0.0f;

	if (path == PATH_KW_KN) {
		KwTensorDesc dx = make2DDesc(ctx.d_x, M, K, KW_F16);
		KwTensorDesc dw = make2DDesc(ctx.d_w_kn, K, N, KW_F16);
		if (!ctx.fp16_out) {
			KwTensorDesc dc = make2DDesc(ctx.d_out, M, N, KW_F32);
			checkKw(kw_rt_gemm(&dx, &dw, &dc, 0, ctx.kw_cand, ctx.stream), "kw_rt_gemm fp32out");
		} else {
			// 附加口径：KernelWeave GEMM 产出 FP32 后显式经 kw_rt_cast 写出 FP16，与 cuBLAS FP16 输出对齐。
			KwTensorDesc dtmp = make2DDesc(ctx.d_kw_f32_tmp, M, N, KW_F32);
			KwTensorDesc dc = make2DDesc(ctx.d_out, M, N, KW_F16);
			checkKw(kw_rt_gemm(&dx, &dw, &dtmp, 0, ctx.kw_cand, ctx.stream), "kw_rt_gemm fp16out tmp");
			checkKw(kw_rt_cast(&dtmp, &dc, ctx.stream), "kw_rt_cast fp16out");
		}
		return;
	}

	if (path == PATH_CUBLAS_KN) {
		checkCublas(cublasGemmEx(
			ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
			N, M, K, &alpha,
			ctx.d_w_kn, CUDA_R_16F, N,
			ctx.d_x, CUDA_R_16F, K,
			&beta,
			ctx.d_out, out_type, N,
			CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "cublasGemmEx KN");
		return;
	}

	if (path == PATH_CUBLAS_NK) {
		checkCublas(cublasGemmEx(
			ctx.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
			N, M, K, &alpha,
			ctx.d_w_nk, CUDA_R_16F, K,
			ctx.d_x, CUDA_R_16F, K,
			&beta,
			ctx.d_out, out_type, N,
			CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "cublasGemmEx NK");
		return;
	}

	if (path == PATH_CUBLASLT_KN) {
		checkCublas(cublasLtMatmul(
			ctx.lt, ctx.lt_kn.op_desc, &alpha,
			ctx.d_w_kn, ctx.lt_kn.a_desc,
			ctx.d_x, ctx.lt_kn.b_desc,
			&beta,
			ctx.d_out, ctx.lt_kn.c_desc,
			ctx.d_out, ctx.lt_kn.c_desc,
			&ctx.lt_kn.algo, ctx.d_ws, ctx.lt_kn.workspace_size, ctx.stream), "cublasLtMatmul KN");
		return;
	}

	checkCublas(cublasLtMatmul(
		ctx.lt, ctx.lt_nk.op_desc, &alpha,
		ctx.d_w_nk, ctx.lt_nk.a_desc,
		ctx.d_x, ctx.lt_nk.b_desc,
		&beta,
		ctx.d_out, ctx.lt_nk.c_desc,
		ctx.d_out, ctx.lt_nk.c_desc,
		&ctx.lt_nk.algo, ctx.d_ws, ctx.lt_nk.workspace_size, ctx.stream), "cublasLtMatmul NK");
}

bool checkAllFinite(const std::vector<uint8_t>& buf, bool fp16_out, const char* tag) {
	if (!fp16_out) {
		const size_t n = buf.size() / sizeof(float);
		const auto* p = reinterpret_cast<const float*>(buf.data());
		for (size_t i = 0; i < n; ++i) {
			if (!std::isfinite(p[i])) {
				std::fprintf(stderr, "FAIL: non-finite FP32 value in %s at %zu\n", tag, i);
				return false;
			}
		}
	} else {
		const size_t n = buf.size() / sizeof(half);
		const auto* p = reinterpret_cast<const half*>(buf.data());
		for (size_t i = 0; i < n; ++i) {
			if (!std::isfinite(__half2float(p[i]))) {
				std::fprintf(stderr, "FAIL: non-finite FP16 value in %s at %zu\n", tag, i);
				return false;
			}
		}
	}
	return true;
}

float checkDiffAndMaxErr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
	bool fp16_out, float atol, float rtol, bool& all_ok) {
	float max_err = 0.0f;
	all_ok = true;
	if (!fp16_out) {
		const size_t n = a.size() / sizeof(float);
		const auto* pa = reinterpret_cast<const float*>(a.data());
		const auto* pb = reinterpret_cast<const float*>(b.data());
		for (size_t i = 0; i < n; ++i) {
			if (!std::isfinite(pa[i]) || !std::isfinite(pb[i])) {
				std::fprintf(stderr, "FAIL: non-finite FP32 output at %zu\n", i);
				all_ok = false;
				return std::numeric_limits<float>::infinity();
			}
			const float diff = std::fabs(pa[i] - pb[i]);
			max_err = std::max(max_err, diff);
			if (diff > atol + rtol * std::fabs(pb[i]))
				all_ok = false;
		}
	} else {
		const size_t n = a.size() / sizeof(half);
		const auto* pa = reinterpret_cast<const half*>(a.data());
		const auto* pb = reinterpret_cast<const half*>(b.data());
		for (size_t i = 0; i < n; ++i) {
			const float fa = __half2float(pa[i]);
			const float fb = __half2float(pb[i]);
			if (!std::isfinite(fa) || !std::isfinite(fb)) {
				std::fprintf(stderr, "FAIL: non-finite FP16 output at %zu\n", i);
				all_ok = false;
				return std::numeric_limits<float>::infinity();
			}
			const float diff = std::fabs(fa - fb);
			max_err = std::max(max_err, diff);
			// FP16 在 |x| 较大区间 1 ULP 会超过固定绝对阈值（如 [8,16) 为 7.8125e-3），需用 allclose。
			if (diff > atol + rtol * std::fabs(fb))
				all_ok = false;
		}
	}
	return max_err;
}

std::vector<uint8_t> readOut(void* d_out, size_t nbytes, cudaStream_t stream) {
	std::vector<uint8_t> host(nbytes);
	checkCuda(cudaMemcpyAsync(host.data(), d_out, nbytes, cudaMemcpyDeviceToHost, stream), "D2H out");
	checkCuda(cudaStreamSynchronize(stream), "sync D2H");
	return host;
}

struct MeasureStat {
	double median_us;
	double min_us;
	double max_us;
};

// 正式计时函数内部不做 Graph 捕获、哨兵覆写或 D2H 拷贝，保证测量窗口干净且无重复捕获开销。
MeasureStat measureOne(const RunCtx& ctx, PathId path, bool use_graph, cudaGraphExec_t graph_exec) {
	cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
	checkCuda(cudaEventCreate(&ev_start), "event create start");
	checkCuda(cudaEventCreate(&ev_stop), "event create stop");

	for (int i = 0; i < ctx.spec->warmup; ++i) {
		if (use_graph) {
			checkCuda(cudaGraphLaunch(graph_exec, ctx.stream), "graph warmup");
		} else {
			launchPath(ctx, path);
		}
	}
	checkCuda(cudaStreamSynchronize(ctx.stream), "sync warmup");

	std::vector<double> round_us;
	round_us.reserve(kInnerRounds);
	for (int r = 0; r < kInnerRounds; ++r) {
		checkCuda(cudaEventRecord(ev_start, ctx.stream), "event record start");
		for (int i = 0; i < ctx.spec->iters; ++i) {
			if (use_graph) {
				checkCuda(cudaGraphLaunch(graph_exec, ctx.stream), "graph iter");
			} else {
				launchPath(ctx, path);
			}
		}
		checkCuda(cudaEventRecord(ev_stop, ctx.stream), "event record stop");
		checkCuda(cudaEventSynchronize(ev_stop), "event sync stop");
		float ms = 0.0f;
		checkCuda(cudaEventElapsedTime(&ms, ev_start, ev_stop), "event elapsed");
		round_us.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(ctx.spec->iters));
	}

	cudaEventDestroy(ev_start);
	cudaEventDestroy(ev_stop);
	return MeasureStat{computeMedian(round_us), computeMin(round_us), computeMax(round_us)};
}

struct RawRow {
	std::string shape;
	int M, N, K;
	std::string output_dtype;
	std::string exec_mode;
	std::string path;
	std::string kw_cand;
	int repeat;
	int position;
	int warmup;
	int iters;
	int inner_rounds;
	double median_us;
	double min_us;
	double max_us;
	float ref_max_err;
	float graph_vs_eager_err;
	int verify_ok;
};

struct SummaryRow {
	std::string shape;
	int M, N, K;
	std::string output_dtype;
	std::string kw_cand;
	std::string exec_mode;
	double med_us[PATH_COUNT];
	std::string best_ext_path;
	double best_ext_us;
	double kw_min_us;
	double kw_max_us;
	double lt_kn_min_us;
	double lt_kn_max_us;
	double best_ext_min_us;
	double best_ext_max_us;
	int kw_vs_lt_kn_wins;
	int kw_vs_lt_kn_losses;
	int kw_vs_lt_kn_ties;
	int kw_vs_best_ext_wins;
	int kw_vs_best_ext_losses;
	int kw_vs_best_ext_ties;
	float kw_max_err;
	float max_all_paths_err;
	float max_graph_vs_eager_err;
	int verify_ok;
};

void writeRawCsv(const std::string& path, const std::vector<RawRow>& rows) {
	std::ofstream ofs(path);
	if (!ofs) {
		std::fprintf(stderr, "Failed to open raw CSV for write: %s\n", path.c_str());
		std::exit(1);
	}
	ofs << "shape,M,N,K,output_dtype,exec_mode,path,kw_candidate,"
	       "repeat,position,warmup,iters,inner_rounds,"
	       "median_us,min_us,max_us,ref_max_err,graph_vs_eager_err,verify_ok\n";
	for (const auto& r : rows) {
		ofs << r.shape << "," << r.M << "," << r.N << "," << r.K << ","
		    << r.output_dtype << "," << r.exec_mode << "," << r.path << "," << r.kw_cand << ","
		    << r.repeat << "," << r.position << "," << r.warmup << "," << r.iters << "," << r.inner_rounds << ","
		    << std::fixed << std::setprecision(4)
		    << r.median_us << "," << r.min_us << "," << r.max_us << ","
		    << std::scientific << std::setprecision(3)
		    << r.ref_max_err << "," << r.graph_vs_eager_err << ","
		    << r.verify_ok << "\n";
	}
}

void writeSummaryCsv(const std::string& path, const std::vector<SummaryRow>& rows) {
	std::ofstream ofs(path);
	if (!ofs) {
		std::fprintf(stderr, "Failed to open summary CSV for write: %s\n", path.c_str());
		std::exit(1);
	}
	ofs << "shape,M,N,K,output_dtype,kw_cand,exec_mode,"
	       "kw_kn_us,cublas_kn_us,cublas_nk_us,cublaslt_kn_us,cublaslt_nk_us,"
	       "best_ext_path,best_ext_us,"
	       "kw_tflops,cublas_kn_tflops,cublaslt_kn_tflops,best_ext_tflops,"
	       "kw_vs_cublas_kn_pct,kw_vs_cublaslt_kn_pct,kw_vs_best_ext_pct,"
	       "kw_min_us,kw_max_us,lt_kn_min_us,lt_kn_max_us,best_ext_min_us,best_ext_max_us,"
	       "kw_vs_lt_kn_wins,kw_vs_lt_kn_losses,kw_vs_lt_kn_ties,"
	       "kw_vs_best_ext_wins,kw_vs_best_ext_losses,kw_vs_best_ext_ties,"
	       "kw_max_err,max_all_paths_err,max_graph_vs_eager_err,verify_ok\n";
	for (const auto& r : rows) {
		const double kw_tf = computeTflops(r.M, r.N, r.K, r.med_us[PATH_KW_KN]);
		const double cb_tf = computeTflops(r.M, r.N, r.K, r.med_us[PATH_CUBLAS_KN]);
		const double lt_tf = computeTflops(r.M, r.N, r.K, r.med_us[PATH_CUBLASLT_KN]);
		const double be_tf = computeTflops(r.M, r.N, r.K, r.best_ext_us);
		const double pct_cb = (cb_tf > 0.0) ? (kw_tf / cb_tf * 100.0) : 0.0;
		const double pct_lt = (lt_tf > 0.0) ? (kw_tf / lt_tf * 100.0) : 0.0;
		const double pct_be = (be_tf > 0.0) ? (kw_tf / be_tf * 100.0) : 0.0;

		ofs << r.shape << "," << r.M << "," << r.N << "," << r.K << ","
		    << r.output_dtype << "," << r.kw_cand << "," << r.exec_mode << ","
		    << std::fixed << std::setprecision(4)
		    << r.med_us[PATH_KW_KN] << "," << r.med_us[PATH_CUBLAS_KN] << ","
		    << r.med_us[PATH_CUBLAS_NK] << "," << r.med_us[PATH_CUBLASLT_KN] << ","
		    << r.med_us[PATH_CUBLASLT_NK] << ","
		    << r.best_ext_path << "," << r.best_ext_us << ","
		    << kw_tf << "," << cb_tf << "," << lt_tf << "," << be_tf << ","
		    << pct_cb << "," << pct_lt << "," << pct_be << ","
		    << r.kw_min_us << "," << r.kw_max_us << ","
		    << r.lt_kn_min_us << "," << r.lt_kn_max_us << ","
		    << r.best_ext_min_us << "," << r.best_ext_max_us << ","
		    << r.kw_vs_lt_kn_wins << "," << r.kw_vs_lt_kn_losses << "," << r.kw_vs_lt_kn_ties << ","
		    << r.kw_vs_best_ext_wins << "," << r.kw_vs_best_ext_losses << "," << r.kw_vs_best_ext_ties << ","
		    << std::scientific << std::setprecision(3)
		    << r.kw_max_err << "," << r.max_all_paths_err << "," << r.max_graph_vs_eager_err << ","
		    << r.verify_ok << "\n";
	}
}

struct SuiteResult {
	std::vector<SummaryRow> summary;
	std::vector<RawRow> raw;
	int eager_checks = 0;
	int graph_checks = 0;
};

SuiteResult runSuite(
	bool fp16_out,
	cublasHandle_t cublas,
	cublasLtHandle_t lt,
	void* d_ws,
	cudaStream_t stream,
	const std::string& filter_shape,
	const std::string& only_path,
	const std::string& only_exec) {
	SuiteResult res;
	const char* out_dtype = fp16_out ? "fp16" : "fp32";
	const char* mode_tag = fp16_out ? "FP16-out (KW=GEMM+Cast)" : "FP32-out (primary)";
	const int n_reps = only_path.empty() ? kRepeats : 1;
	std::printf("\n=== V3.4 Single-Op Benchmark: %s (repeats=%d, inner_rounds=%d) ===\n",
		mode_tag, n_reps, kInnerRounds);

	for (const ShapeSpec& spec : kShapes) {
		if (!filter_shape.empty() && filter_shape != spec.name)
			continue;

		const size_t x_elems = static_cast<size_t>(spec.M) * spec.K;
		const size_t w_elems = static_cast<size_t>(spec.K) * spec.N;
		const size_t out_elems = static_cast<size_t>(spec.M) * spec.N;
		const size_t out_elem_bytes = fp16_out ? sizeof(half) : sizeof(float);
		const size_t out_bytes = out_elems * out_elem_bytes;

		std::mt19937 rng(3400 + spec.M + spec.N + spec.K);
		std::normal_distribution<float> dist(0.0f, 0.25f);
		std::vector<half> h_x(x_elems), h_w_nk(w_elems), h_w_kn(w_elems);
		for (size_t i = 0; i < x_elems; ++i)
			h_x[i] = __float2half(dist(rng));
		for (int n = 0; n < spec.N; ++n) {
			for (int k = 0; k < spec.K; ++k) {
				const half v = __float2half(dist(rng));
				h_w_nk[static_cast<size_t>(n) * spec.K + k] = v;
				h_w_kn[static_cast<size_t>(k) * spec.N + n] = v;
			}
		}

		void *d_x = nullptr, *d_w_kn = nullptr, *d_w_nk = nullptr, *d_out = nullptr, *d_kw_tmp = nullptr;
		checkCuda(cudaMalloc(&d_x, x_elems * sizeof(half)), "malloc x");
		checkCuda(cudaMalloc(&d_w_kn, w_elems * sizeof(half)), "malloc w_kn");
		checkCuda(cudaMalloc(&d_w_nk, w_elems * sizeof(half)), "malloc w_nk");
		checkCuda(cudaMalloc(&d_out, out_bytes), "malloc out");
		checkCuda(cudaMalloc(&d_kw_tmp, out_elems * sizeof(float)), "malloc kw_tmp");
		checkCuda(cudaMemcpyAsync(d_x, h_x.data(), x_elems * sizeof(half), cudaMemcpyHostToDevice, stream), "H2D x");
		checkCuda(cudaMemcpyAsync(d_w_kn, h_w_kn.data(), w_elems * sizeof(half), cudaMemcpyHostToDevice, stream), "H2D w_kn");
		checkCuda(cudaMemcpyAsync(d_w_nk, h_w_nk.data(), w_elems * sizeof(half), cudaMemcpyHostToDevice, stream), "H2D w_nk");
		checkCuda(cudaStreamSynchronize(stream), "sync H2D");

		RunCtx ctx{};
		ctx.spec = &spec;
		ctx.fp16_out = fp16_out;
		ctx.kw_cand = kw::selectGemmCandidate(KW_F16, false, spec.M, spec.N, spec.K);
		ctx.cublas = cublas;
		ctx.lt = lt;
		ctx.lt_kn.init(lt, spec.M, spec.N, spec.K, false, fp16_out ? CUDA_R_16F : CUDA_R_32F);
		ctx.lt_nk.init(lt, spec.M, spec.N, spec.K, true, fp16_out ? CUDA_R_16F : CUDA_R_32F);
		ctx.d_x = d_x;
		ctx.d_w_kn = d_w_kn;
		ctx.d_w_nk = d_w_nk;
		ctx.d_out = d_out;
		ctx.d_kw_f32_tmp = d_kw_tmp;
		ctx.d_ws = d_ws;
		ctx.stream = stream;

		// 数值校验容差：FP32-out 用绝对容差 2e-3，FP16-out 用 allclose (atol=2e-3, rtol=2e-3)。
		const float num_atol = 2e-3f;
		const float num_rtol = fp16_out ? 2e-3f : 0.0f;

		// 参考输出也使用 0xFF (-NaN) 哨兵覆写，确保未写回位置直接触发非有限值检查。
		checkCuda(cudaMemsetAsync(d_out, 0xFF, out_bytes, stream), "sentinel ref");
		launchPath(ctx, PATH_CUBLAS_KN);
		const std::vector<uint8_t> ref_bytes = readOut(d_out, out_bytes, stream);
		if (!checkAllFinite(ref_bytes, fp16_out, spec.name))
			std::exit(1);

		// 1) Eager 全路径数值校验。
		std::vector<uint8_t> eager_bytes[PATH_COUNT];
		float eager_err[PATH_COUNT] = {};
		bool eager_ok[PATH_COUNT] = {};
		float max_eager_err = 0.0f;
		for (int p = 0; p < PATH_COUNT; ++p) {
			if (!only_path.empty() && only_path != kPathNames[p])
				continue;
			checkCuda(cudaMemsetAsync(d_out, 0xFF, out_bytes, stream), "sentinel eager");
			if (fp16_out && p == PATH_KW_KN)
				checkCuda(cudaMemsetAsync(d_kw_tmp, 0xFF, out_elems * sizeof(float), stream), "sentinel kw_tmp eager");
			launchPath(ctx, static_cast<PathId>(p));
			eager_bytes[p] = readOut(d_out, out_bytes, stream);
			bool ok = false;
			const float err = checkDiffAndMaxErr(eager_bytes[p], ref_bytes, fp16_out, num_atol, num_rtol, ok);
			eager_err[p] = err;
			eager_ok[p] = ok;
			max_eager_err = std::max(max_eager_err, err);
			++res.eager_checks;
			if (!ok) {
				std::fprintf(stderr, "FAIL: [%s/%s/%s/eager] max_err=%.3e (atol=%.1e, rtol=%.1e)\n",
					spec.name, out_dtype, kPathNames[p], err, num_atol, num_rtol);
				std::exit(1);
			}
		}

		// 2) Graph 一次性捕获、哨兵覆写与全路径真实回放数值校验（与 Eager 独立记录）。
		cudaGraph_t graphs[PATH_COUNT] = {};
		cudaGraphExec_t graph_execs[PATH_COUNT] = {};
		float graph_err[PATH_COUNT] = {};
		float graph_vs_eager_err[PATH_COUNT] = {};
		bool graph_ok[PATH_COUNT] = {};
		float max_graph_err = 0.0f;
		float max_gve_err = 0.0f;
		const bool need_graph = only_exec.empty() || only_exec == "graph";
		if (need_graph) {
			for (int p = 0; p < PATH_COUNT; ++p) {
				if (!only_path.empty() && only_path != kPathNames[p])
					continue;
				checkCuda(cudaStreamSynchronize(stream), "sync before capture");
				checkCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture");
				launchPath(ctx, static_cast<PathId>(p));
				checkCuda(cudaStreamEndCapture(stream, &graphs[p]), "end capture");
				checkCuda(cudaGraphInstantiate(&graph_execs[p], graphs[p], nullptr, nullptr, 0), "graph instantiate");

				// 哨兵 0xFF 覆写最终输出（及 FP16 附加口径的临时 FP32 缓冲），再执行真实 GraphLaunch。
				checkCuda(cudaMemsetAsync(d_out, 0xFF, out_bytes, stream), "sentinel graph");
				if (fp16_out && p == PATH_KW_KN)
					checkCuda(cudaMemsetAsync(d_kw_tmp, 0xFF, out_elems * sizeof(float), stream), "sentinel kw_tmp graph");
				checkCuda(cudaGraphLaunch(graph_execs[p], stream), "graph verify launch");
				const std::vector<uint8_t> g_bytes = readOut(d_out, out_bytes, stream);

				bool ref_ok = false;
				const float r_err = checkDiffAndMaxErr(g_bytes, ref_bytes, fp16_out, num_atol, num_rtol, ref_ok);
				bool gve_ok = false;
				const float gve = checkDiffAndMaxErr(g_bytes, eager_bytes[p], fp16_out, num_atol, num_rtol, gve_ok);

				graph_err[p] = r_err;
				graph_vs_eager_err[p] = gve;
				graph_ok[p] = ref_ok && gve_ok;
				max_graph_err = std::max(max_graph_err, r_err);
				max_gve_err = std::max(max_gve_err, gve);
				++res.graph_checks;
				if (!graph_ok[p]) {
					std::fprintf(stderr, "FAIL: [%s/%s/%s/graph] ref_err=%.3e g_vs_e=%.3e (atol=%.1e, rtol=%.1e)\n",
						spec.name, out_dtype, kPathNames[p], r_err, gve, num_atol, num_rtol);
					std::exit(1);
				}
			}
			std::printf("[VERIFY] %-12s | %-4s | eager_max_err=%.2e | graph_max_err=%.2e | graph_vs_eager=%.2e | PASS\n",
				spec.name, out_dtype, max_eager_err, max_graph_err, max_gve_err);
		} else {
			std::printf("[VERIFY] %-12s | %-4s | eager_max_err=%.2e | graph=skipped (only-exec=%s) | PASS\n",
				spec.name, out_dtype, max_eager_err, only_exec.c_str());
		}

		// 3) 正式计时：分别采集 eager 与 graph；5 条路径循环轮换 10 轮。
		const std::string cand_str = kw::gemmCandidateName(ctx.kw_cand);
		for (int em = 0; em < 2; ++em) {
			const bool use_graph = (em == 1);
			const char* exec_name = use_graph ? "graph" : "eager";
			if (!only_exec.empty() && only_exec != exec_name)
				continue;

			std::vector<double> samples[PATH_COUNT];
			for (int rep = 0; rep < n_reps; ++rep) {
				for (int step = 0; step < PATH_COUNT; ++step) {
					const int p = (rep + step) % PATH_COUNT;
					if (!only_path.empty() && only_path != kPathNames[p])
						continue;
					const MeasureStat st = measureOne(ctx, static_cast<PathId>(p), use_graph, graph_execs[p]);
					samples[p].push_back(st.median_us);

					RawRow rr{};
					rr.shape = spec.name;
					rr.M = spec.M;
					rr.N = spec.N;
					rr.K = spec.K;
					rr.output_dtype = out_dtype;
					rr.exec_mode = exec_name;
					rr.path = kPathNames[p];
					rr.kw_cand = cand_str;
					rr.repeat = rep;
					rr.position = step;
					rr.warmup = spec.warmup;
					rr.iters = spec.iters;
					rr.inner_rounds = kInnerRounds;
					rr.median_us = st.median_us;
					rr.min_us = st.min_us;
					rr.max_us = st.max_us;
					rr.ref_max_err = use_graph ? graph_err[p] : eager_err[p];
					rr.graph_vs_eager_err = use_graph ? graph_vs_eager_err[p] : 0.0f;
					rr.verify_ok = (use_graph ? graph_ok[p] : eager_ok[p]) ? 1 : 0;
					res.raw.push_back(rr);
				}
			}

			SummaryRow row{};
			row.shape = spec.name;
			row.M = spec.M;
			row.N = spec.N;
			row.K = spec.K;
			row.output_dtype = out_dtype;
			row.kw_cand = cand_str;
			row.exec_mode = exec_name;
			row.verify_ok = 1;
			row.max_all_paths_err = 0.0f;
			row.max_graph_vs_eager_err = 0.0f;
			for (int p = 0; p < PATH_COUNT; ++p) {
				row.med_us[p] = samples[p].empty() ? 0.0 : computeMedian(samples[p]);
				const float p_err = use_graph ? graph_err[p] : eager_err[p];
				row.max_all_paths_err = std::max(row.max_all_paths_err, p_err);
				if (use_graph)
					row.max_graph_vs_eager_err = std::max(row.max_graph_vs_eager_err, graph_vs_eager_err[p]);
			}
			row.kw_max_err = use_graph ? graph_err[PATH_KW_KN] : eager_err[PATH_KW_KN];

			// 在 4 条外部基线路径中选择当前 Shape/口径下实测最快者，防止只看有利的 KN 布局。
			int best_ext_idx = PATH_CUBLAS_KN;
			double best_ext_val = std::numeric_limits<double>::infinity();
			for (int p = PATH_CUBLAS_KN; p <= PATH_CUBLASLT_NK; ++p) {
				if (!samples[p].empty() && row.med_us[p] < best_ext_val) {
					best_ext_val = row.med_us[p];
					best_ext_idx = p;
				}
			}
			if (!std::isfinite(best_ext_val))
				best_ext_val = 0.0;
			row.best_ext_path = kPathNames[best_ext_idx];
			row.best_ext_us = best_ext_val;

			row.kw_min_us = computeMin(samples[PATH_KW_KN]);
			row.kw_max_us = computeMax(samples[PATH_KW_KN]);
			row.lt_kn_min_us = computeMin(samples[PATH_CUBLASLT_KN]);
			row.lt_kn_max_us = computeMax(samples[PATH_CUBLASLT_KN]);
			row.best_ext_min_us = computeMin(samples[best_ext_idx]);
			row.best_ext_max_us = computeMax(samples[best_ext_idx]);

			countPairedWlt(samples[PATH_KW_KN], samples[PATH_CUBLASLT_KN],
				row.kw_vs_lt_kn_wins, row.kw_vs_lt_kn_losses, row.kw_vs_lt_kn_ties);
			countPairedWlt(samples[PATH_KW_KN], samples[best_ext_idx],
				row.kw_vs_best_ext_wins, row.kw_vs_best_ext_losses, row.kw_vs_best_ext_ties);

			res.summary.push_back(row);

			const double kw_tf = computeTflops(spec.M, spec.N, spec.K, row.med_us[PATH_KW_KN]);
			const double lt_tf = computeTflops(spec.M, spec.N, spec.K, row.med_us[PATH_CUBLASLT_KN]);
			const double be_tf = computeTflops(spec.M, spec.N, spec.K, row.best_ext_us);
			const double pct_lt = (lt_tf > 0.0) ? (kw_tf / lt_tf * 100.0) : 0.0;
			const double pct_be = (be_tf > 0.0) ? (kw_tf / be_tf * 100.0) : 0.0;
			std::printf(
				"[%-12s | %-5s | %-15s] kw=%7.2f | cb_kn=%6.2f cb_nk=%6.2f lt_kn=%6.2f lt_nk=%6.2f | "
				"best=%s(%.2f) | kw/lt_kn=%5.1f%% (%d/%d/%d) | kw/best=%5.1f%% (%d/%d/%d) | err=%.2e\n",
				spec.name, exec_name, row.kw_cand.c_str(),
				row.med_us[PATH_KW_KN], row.med_us[PATH_CUBLAS_KN], row.med_us[PATH_CUBLAS_NK],
				row.med_us[PATH_CUBLASLT_KN], row.med_us[PATH_CUBLASLT_NK],
				row.best_ext_path.c_str(), row.best_ext_us,
				pct_lt, row.kw_vs_lt_kn_wins, row.kw_vs_lt_kn_losses, row.kw_vs_lt_kn_ties,
				pct_be, row.kw_vs_best_ext_wins, row.kw_vs_best_ext_losses, row.kw_vs_best_ext_ties,
				row.kw_max_err);
		}

		for (int p = 0; p < PATH_COUNT; ++p) {
			if (graph_execs[p]) cudaGraphExecDestroy(graph_execs[p]);
			if (graphs[p]) cudaGraphDestroy(graphs[p]);
		}
		ctx.lt_kn.destroy();
		ctx.lt_nk.destroy();
		cudaFree(d_x);
		cudaFree(d_w_kn);
		cudaFree(d_w_nk);
		cudaFree(d_out);
		cudaFree(d_kw_tmp);
	}
	return res;
}

}  // namespace

int main(int argc, char** argv) {
	std::string out_dir = "experiments/04_v3_4_external_baselines/results";
	std::string filter_shape;
	std::string only_path;
	std::string only_exec;
	bool skip_fp16_out = false;

	for (int i = 1; i < argc; ++i) {
		const std::string arg = argv[i];
		if (arg == "--out-dir" && i + 1 < argc) {
			out_dir = argv[++i];
		} else if (arg == "--filter" && i + 1 < argc) {
			filter_shape = argv[++i];
		} else if (arg == "--only-path" && i + 1 < argc) {
			only_path = argv[++i];
		} else if (arg == "--only-exec" && i + 1 < argc) {
			only_exec = argv[++i];
		} else if (arg == "--skip-fp16-out") {
			skip_fp16_out = true;
		} else {
			std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str());
			return 1;
		}
	}

	if ((!filter_shape.empty() && std::none_of(std::begin(kShapes), std::end(kShapes),
			[&](const ShapeSpec& s) { return filter_shape == s.name; })) ||
		(!only_path.empty() && std::find(std::begin(kPathNames), std::end(kPathNames), only_path) == std::end(kPathNames)) ||
		(!only_exec.empty() && only_exec != "eager" && only_exec != "graph")) {
		std::fprintf(stderr, "Invalid --filter, --only-path or --only-exec: no benchmark run.\n");
		return 1;
	}
	const bool is_full_run = filter_shape.empty() && only_path.empty() && only_exec.empty() && !skip_fp16_out;

	cudaStream_t stream = nullptr;
	checkCuda(cudaStreamCreate(&stream), "stream create");

	void* d_ws = nullptr;
	checkCuda(cudaMalloc(&d_ws, kCublasWorkspaceBytes), "malloc cublas ws");

	cublasHandle_t cublas = nullptr;
	cublasLtHandle_t lt = nullptr;
	checkCublas(cublasCreate(&cublas), "cublas create");
	checkCublas(cublasSetStream(cublas, stream), "cublas set stream");
	// 提前绑定静态 Workspace，确保 cuBLAS 在 CUDA Graph 捕获期间不会内部调 cudaMalloc。
	checkCublas(cublasSetWorkspace(cublas, d_ws, kCublasWorkspaceBytes), "cublas set workspace");
	checkCublas(cublasLtCreate(&lt), "cublasLt create");

	const auto fp32_res = runSuite(false, cublas, lt, d_ws, stream, filter_shape, only_path, only_exec);

	int total_eager = fp32_res.eager_checks;
	int total_graph = fp32_res.graph_checks;
	if (!skip_fp16_out) {
		const auto fp16_res = runSuite(true, cublas, lt, d_ws, stream, filter_shape, only_path, only_exec);
		total_eager += fp16_res.eager_checks;
		total_graph += fp16_res.graph_checks;
		if (is_full_run) {
			// 两种精度都完成验证与计时后才更新正式结果。
			writeSummaryCsv(out_dir + "/v3_4_gemm_fp32out.csv", fp32_res.summary);
			writeRawCsv(out_dir + "/v3_4_gemm_fp32out_raw.csv", fp32_res.raw);
			writeSummaryCsv(out_dir + "/v3_4_gemm_fp16out.csv", fp16_res.summary);
			writeRawCsv(out_dir + "/v3_4_gemm_fp16out_raw.csv", fp16_res.raw);
			std::printf("[OK] Saved summary and raw CSVs under %s (stable>=%d/%d)\n",
				out_dir.c_str(), kStableMinWins, kRepeats);
		}
	}

	std::printf("\n[SUMMARY] Verification passed: eager_checks=%d graph_checks=%d write_official_csv=%d\n",
		total_eager, total_graph, is_full_run ? 1 : 0);

	cublasLtDestroy(lt);
	cublasDestroy(cublas);
	cudaFree(d_ws);
	cudaStreamDestroy(stream);
	return 0;
}

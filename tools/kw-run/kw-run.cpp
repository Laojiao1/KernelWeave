#include "KernelWeave/Common/ABI.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <cuda_fp16.h>

namespace {

#define CUDA_CHECK(expr)                                                            \
	do {                                                                            \
		cudaError_t _err = (expr);                                                  \
		if (_err != cudaSuccess) {                                                  \
			std::ostringstream _oss;                                                \
			_oss << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "         \
			     << cudaGetErrorString(_err);                                       \
			throw std::runtime_error(_oss.str());                                   \
		}                                                                           \
	} while (0)

// --- 极简零依赖 JSON 解析器（仅覆盖 weights.json 所需的 Object/Array/String/Int） ---
struct JsonValue {
	enum class Kind { Null, Int, String, Array, Object };

	Kind kind = Kind::Null;
	int64_t int_val = 0;
	std::string str_val;
	std::vector<JsonValue> arr_val;
	std::map<std::string, JsonValue> obj_val;

	const JsonValue& at(const std::string& key) const {
		if (kind != Kind::Object) {
			throw std::runtime_error("JSON node is not an object when accessing key: " + key);
		}
		auto it = obj_val.find(key);
		if (it == obj_val.end()) {
			throw std::runtime_error("Missing required JSON key: " + key);
		}
		return it->second;
	}
};

class MiniJsonParser {
public:
	explicit MiniJsonParser(const std::string& text) : text_(text), pos_(0) {}

	JsonValue parse() {
		skipWhitespace();
		JsonValue v = parseValue();
		skipWhitespace();
		if (pos_ != text_.size()) {
			throw std::runtime_error("Unexpected trailing characters in weights.json");
		}
		return v;
	}

private:
	const std::string& text_;
	size_t pos_;

	void skipWhitespace() {
		while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_]))) {
			++pos_;
		}
	}

	char peek() const {
		if (pos_ >= text_.size()) {
			throw std::runtime_error("Unexpected EOF while parsing JSON");
		}
		return text_[pos_];
	}

	void expect(char ch) {
		skipWhitespace();
		if (peek() != ch) {
			throw std::runtime_error(std::string("Expected '") + ch + "' in JSON");
		}
		++pos_;
	}

	JsonValue parseValue() {
		skipWhitespace();
		char c = peek();
		if (c == '{') return parseObject();
		if (c == '[') return parseArray();
		if (c == '"') return parseStringValue();
		if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parseInt();
		throw std::runtime_error(std::string("Unsupported JSON token starting with '") + c + "'");
	}

	std::string parseRawString() {
		expect('"');
		std::string out;
		while (pos_ < text_.size()) {
			char c = text_[pos_++];
			if (c == '"') return out;
			if (c == '\\') {
				if (pos_ >= text_.size()) {
					throw std::runtime_error("Incomplete escape sequence in JSON string");
				}
				char esc = text_[pos_++];
				if (esc == '"' || esc == '\\' || esc == '/') out.push_back(esc);
				else if (esc == 'n') out.push_back('\n');
				else if (esc == 't') out.push_back('\t');
				else out.push_back(esc);
			} else {
				out.push_back(c);
			}
		}
		throw std::runtime_error("Unterminated JSON string");
	}

	JsonValue parseStringValue() {
		JsonValue v;
		v.kind = JsonValue::Kind::String;
		v.str_val = parseRawString();
		return v;
	}

	JsonValue parseInt() {
		size_t start = pos_;
		if (text_[pos_] == '-') ++pos_;
		while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
			++pos_;
		}
		JsonValue v;
		v.kind = JsonValue::Kind::Int;
		v.int_val = std::stoll(text_.substr(start, pos_ - start));
		return v;
	}

	JsonValue parseArray() {
		expect('[');
		JsonValue v;
		v.kind = JsonValue::Kind::Array;
		skipWhitespace();
		if (peek() == ']') {
			++pos_;
			return v;
		}
		while (true) {
			v.arr_val.push_back(parseValue());
			skipWhitespace();
			if (peek() == ']') {
				++pos_;
				return v;
			}
			expect(',');
		}
	}

	JsonValue parseObject() {
		expect('{');
		JsonValue v;
		v.kind = JsonValue::Kind::Object;
		skipWhitespace();
		if (peek() == '}') {
			++pos_;
			return v;
		}
		while (true) {
			skipWhitespace();
			std::string key = parseRawString();
			expect(':');
			v.obj_val[key] = parseValue();
			skipWhitespace();
			if (peek() == '}') {
				++pos_;
				return v;
			}
			expect(',');
		}
	}
};

// --- 模型清单与张量描述符辅助函数 ---
struct TensorSpec {
	std::string name;
	int32_t dtype = KW_F32;
	std::vector<int64_t> shape;
	int64_t offset = 0;  // 仅权重使用：在 weights.bin 内的字节偏移
	int64_t nbytes = 0;
};

struct ModelManifest {
	std::string bin_file;
	std::vector<TensorSpec> inputs;
	std::vector<TensorSpec> outputs;
	std::vector<TensorSpec> weights;
};

int32_t parseDType(const std::string& s) {
	if (s == "f32") return KW_F32;
	if (s == "f16") return KW_F16;
	throw std::runtime_error("Unsupported dtype in weights.json: " + s);
}

int64_t dtypeByteSize(int32_t dtype) {
	if (dtype == KW_F32) return 4;
	if (dtype == KW_F16) return 2;
	throw std::runtime_error("Unsupported KwDType enum value");
}

KwTensorDesc makeTensorDesc(void* device_ptr, int32_t dtype, const std::vector<int64_t>& shape) {
	if (shape.empty() || shape.size() > 4) {
		throw std::runtime_error("KwTensorDesc supports rank 1..4 only");
	}
	KwTensorDesc desc{};
	desc.data = device_ptr;
	desc.rank = static_cast<int32_t>(shape.size());
	desc.dtype = dtype;
	// 按行主序连续布局计算 strides（以元素个数计，与 ABI.h 严格一致）。
	int64_t stride = 1;
	for (int i = desc.rank - 1; i >= 0; --i) {
		desc.sizes[i] = shape[i];
		desc.strides[i] = stride;
		stride *= shape[i];
	}
	return desc;
}

TensorSpec parseTensorSpec(const JsonValue& node, bool is_weight) {
	TensorSpec spec;
	spec.name = node.at("name").str_val;
	spec.dtype = parseDType(node.at("dtype").str_val);
	const auto& shape_arr = node.at("shape").arr_val;
	int64_t elems = 1;
	for (const auto& dim_node : shape_arr) {
		spec.shape.push_back(dim_node.int_val);
		elems *= dim_node.int_val;
	}
	spec.nbytes = elems * dtypeByteSize(spec.dtype);
	if (is_weight) {
		spec.offset = node.at("offset").int_val;
		int64_t json_nbytes = node.at("nbytes").int_val;
		if (json_nbytes != spec.nbytes) {
			throw std::runtime_error("Weight nbytes mismatch in weights.json for: " + spec.name);
		}
	}
	return spec;
}

std::string readTextFile(const std::string& path) {
	std::ifstream ifs(path);
	if (!ifs) {
		throw std::runtime_error("Failed to open file: " + path);
	}
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return oss.str();
}

std::vector<uint8_t> readBinaryFile(const std::string& path) {
	std::ifstream ifs(path, std::ios::binary | std::ios::ate);
	if (!ifs) {
		throw std::runtime_error("Failed to open binary file: " + path);
	}
	std::streamsize size = ifs.tellg();
	ifs.seekg(0, std::ios::beg);
	std::vector<uint8_t> buf(static_cast<size_t>(size));
	if (size > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), size)) {
		throw std::runtime_error("Failed to read binary file: " + path);
	}
	return buf;
}

void writeBinaryFile(const std::string& path, const std::vector<uint8_t>& buf) {
	std::ofstream ofs(path, std::ios::binary);
	if (!ofs) {
		throw std::runtime_error("Failed to open output file for writing: " + path);
	}
	if (!buf.empty()) {
		ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
	}
}

ModelManifest loadManifest(const std::string& json_path) {
	JsonValue root = MiniJsonParser(readTextFile(json_path)).parse();
	ModelManifest m;
	m.bin_file = root.at("bin_file").str_val;
	for (const auto& item : root.at("inputs").arr_val) {
		m.inputs.push_back(parseTensorSpec(item, false));
	}
	for (const auto& item : root.at("outputs").arr_val) {
		m.outputs.push_back(parseTensorSpec(item, false));
	}
	for (const auto& item : root.at("weights").arr_val) {
		m.weights.push_back(parseTensorSpec(item, true));
	}
	return m;
}

void printUsage() {
	std::cerr << "Usage: kw-run --model-dir <dir> [--input <in.bin>] [--output <out.bin>] "
	             "[--warmup <N>] [--iters <N>] [--rounds <N>]\n";
}

}  // namespace

int main(int argc, char** argv) {
	std::string model_dir;
	std::string input_path;
	std::string output_path;
	int warmup = 5;
	int iters = 20;
	int rounds = 1;

	for (int i = 1; i < argc; ++i) {
		std::string arg = argv[i];
		if (arg == "--model-dir" && i + 1 < argc) {
			model_dir = argv[++i];
		} else if (arg == "--input" && i + 1 < argc) {
			input_path = argv[++i];
		} else if (arg == "--output" && i + 1 < argc) {
			output_path = argv[++i];
		} else if (arg == "--warmup" && i + 1 < argc) {
			warmup = std::stoi(argv[++i]);
		} else if (arg == "--iters" && i + 1 < argc) {
			iters = std::stoi(argv[++i]);
		} else if (arg == "--rounds" && i + 1 < argc) {
			rounds = std::stoi(argv[++i]);
		} else {
			printUsage();
			return 1;
		}
	}
	if (rounds < 1) {
		rounds = 1;
	}

	if (model_dir.empty()) {
		printUsage();
		return 1;
	}

	void* so_handle = nullptr;
	void* d_weights_blob = nullptr;
	std::vector<void*> d_inputs;
	std::vector<void*> d_outputs;
	cudaStream_t stream = nullptr;

	auto cleanup = [&]() {
		for (void* p : d_inputs) {
			if (p) cudaFree(p);
		}
		for (void* p : d_outputs) {
			if (p) cudaFree(p);
		}
		if (d_weights_blob) cudaFree(d_weights_blob);
		if (stream) cudaStreamDestroy(stream);
		if (so_handle) dlclose(so_handle);
	};

	try {
		// 1. 解析部署清单 weights.json。
		ModelManifest manifest = loadManifest(model_dir + "/weights.json");
		if (manifest.inputs.empty() || manifest.outputs.empty()) {
			throw std::runtime_error("Model manifest must have at least 1 input and 1 output");
		}

		// 2. 动态加载 AOT 产物 model.so 并解析统一 C ABI 入口符号 kw_model_forward。
		std::string so_path = model_dir + "/model.so";
		so_handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (!so_handle) {
			throw std::runtime_error(std::string("dlopen failed: ") + dlerror());
		}
		dlerror();  // 清空旧错误状态
		auto forward_fn = reinterpret_cast<KwModelForwardFn>(dlsym(so_handle, "kw_model_forward"));
		const char* sym_err = dlerror();
		if (sym_err != nullptr || forward_fn == nullptr) {
			throw std::runtime_error(std::string("dlsym(kw_model_forward) failed: ") +
			                         (sym_err ? sym_err : "null symbol"));
		}

		// 3. 一次性上传整块 weights.bin 到 GPU，再按 offset 切片构建 KwWeightTable。
		std::vector<uint8_t> weights_blob = readBinaryFile(model_dir + "/" + manifest.bin_file);
		if (!weights_blob.empty()) {
			CUDA_CHECK(cudaMalloc(&d_weights_blob, weights_blob.size()));
			CUDA_CHECK(cudaMemcpy(d_weights_blob, weights_blob.data(), weights_blob.size(),
			                      cudaMemcpyHostToDevice));
		}

		std::vector<KwWeightEntry> weight_entries;
		weight_entries.reserve(manifest.weights.size());
		for (const auto& w : manifest.weights) {
			if (w.offset < 0 || static_cast<size_t>(w.offset + w.nbytes) > weights_blob.size()) {
				throw std::runtime_error("Weight slice out of weights.bin bounds: " + w.name);
			}
			void* dev_ptr = static_cast<uint8_t*>(d_weights_blob) + w.offset;
			if (reinterpret_cast<uintptr_t>(dev_ptr) % 256 != 0) {
				throw std::runtime_error("Weight device pointer is not 256B aligned: " + w.name);
			}
			KwWeightEntry entry{};
			entry.name = w.name.c_str();
			entry.desc = makeTensorDesc(dev_ptr, w.dtype, w.shape);
			weight_entries.push_back(entry);
		}
		KwWeightTable weight_table{
			weight_entries.empty() ? nullptr : weight_entries.data(),
			static_cast<int32_t>(weight_entries.size()),
		};

		// 4. 准备输入与输出 GPU 显存缓冲，并创建单一执行流 cudaStream_t。
		CUDA_CHECK(cudaStreamCreate(&stream));

		std::vector<KwTensorDesc> input_descs;
		input_descs.reserve(manifest.inputs.size());
		for (size_t i = 0; i < manifest.inputs.size(); ++i) {
			const auto& spec = manifest.inputs[i];
			void* d_in = nullptr;
			CUDA_CHECK(cudaMalloc(&d_in, static_cast<size_t>(spec.nbytes)));
			d_inputs.push_back(d_in);

			std::vector<uint8_t> host_in;
			if (i == 0 && !input_path.empty()) {
				host_in = readBinaryFile(input_path);
				if (static_cast<int64_t>(host_in.size()) != spec.nbytes) {
					throw std::runtime_error("Input file byte size does not match model input shape");
				}
			} else {
				// 未指定 --input 时填充确定性小数值，方便独立 CLI 快速压测（同时支持 FP32 与 FP16）。
				host_in.resize(static_cast<size_t>(spec.nbytes), 0);
				if (spec.dtype == KW_F32) {
					float* fptr = reinterpret_cast<float*>(host_in.data());
					int64_t n = spec.nbytes / 4;
					for (int64_t k = 0; k < n; ++k) {
						fptr[k] = static_cast<float>((k % 13) - 6) * 0.1f;
					}
				} else if (spec.dtype == KW_F16) {
					half* hptr = reinterpret_cast<half*>(host_in.data());
					int64_t n = spec.nbytes / 2;
					for (int64_t k = 0; k < n; ++k) {
						hptr[k] = __float2half(static_cast<float>((k % 13) - 6) * 0.1f);
					}
				}
			}
			CUDA_CHECK(cudaMemcpyAsync(d_in, host_in.data(), static_cast<size_t>(spec.nbytes),
			                           cudaMemcpyHostToDevice, stream));
			input_descs.push_back(makeTensorDesc(d_in, spec.dtype, spec.shape));
		}

		std::vector<KwTensorDesc> output_descs;
		output_descs.reserve(manifest.outputs.size());
		for (const auto& spec : manifest.outputs) {
			void* d_out = nullptr;
			CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(spec.nbytes)));
			CUDA_CHECK(cudaMemsetAsync(d_out, 0, static_cast<size_t>(spec.nbytes), stream));
			d_outputs.push_back(d_out);
			output_descs.push_back(makeTensorDesc(d_out, spec.dtype, spec.shape));
		}

		// 5. 先执行 1 次完整验证前向，同步并回拷输出，确保落盘数值干净可复现。
		int32_t rc = forward_fn(
			input_descs.data(), static_cast<int32_t>(input_descs.size()),
			output_descs.data(), static_cast<int32_t>(output_descs.size()),
			&weight_table, static_cast<void*>(stream));
		if (rc != KW_OK) {
			throw std::runtime_error("kw_model_forward failed with status code: " + std::to_string(rc));
		}
		CUDA_CHECK(cudaStreamSynchronize(stream));

		std::vector<uint8_t> host_out(static_cast<size_t>(manifest.outputs[0].nbytes));
		CUDA_CHECK(cudaMemcpy(host_out.data(), d_outputs[0], host_out.size(), cudaMemcpyDeviceToHost));
		if (!output_path.empty()) {
			writeBinaryFile(output_path, host_out);
		}

		// 6. 可选稳态 GPU 延迟计时：单次充分 warmup 锁定升频后，按 rounds 采集多批 CUDA Event 耗时。
		float avg_ms = 0.0f;
		float median_ms = 0.0f;
		float min_ms = 0.0f;
		float max_ms = 0.0f;
		if (iters > 0) {
			for (int w = 0; w < warmup; ++w) {
				rc = forward_fn(
					input_descs.data(), static_cast<int32_t>(input_descs.size()),
					output_descs.data(), static_cast<int32_t>(output_descs.size()),
					&weight_table, static_cast<void*>(stream));
				if (rc != KW_OK) {
					throw std::runtime_error("kw_model_forward failed during warmup");
				}
			}
			CUDA_CHECK(cudaStreamSynchronize(stream));

			cudaEvent_t ev_start = nullptr;
			cudaEvent_t ev_stop = nullptr;
			CUDA_CHECK(cudaEventCreate(&ev_start));
			CUDA_CHECK(cudaEventCreate(&ev_stop));

			std::vector<float> round_avgs;
			round_avgs.reserve(static_cast<size_t>(rounds));
			double sum_avg = 0.0;

			for (int r = 0; r < rounds; ++r) {
				CUDA_CHECK(cudaEventRecord(ev_start, stream));
				for (int it = 0; it < iters; ++it) {
					rc = forward_fn(
						input_descs.data(), static_cast<int32_t>(input_descs.size()),
						output_descs.data(), static_cast<int32_t>(output_descs.size()),
						&weight_table, static_cast<void*>(stream));
					if (rc != KW_OK) {
						throw std::runtime_error("kw_model_forward failed during benchmark");
					}
				}
				CUDA_CHECK(cudaEventRecord(ev_stop, stream));
				CUDA_CHECK(cudaEventSynchronize(ev_stop));
				float total_ms = 0.0f;
				CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev_start, ev_stop));
				float per_iter_ms = total_ms / static_cast<float>(iters);
				round_avgs.push_back(per_iter_ms);
				sum_avg += static_cast<double>(per_iter_ms);
			}

			cudaEventDestroy(ev_start);
			cudaEventDestroy(ev_stop);

			std::sort(round_avgs.begin(), round_avgs.end());
			avg_ms = static_cast<float>(sum_avg / static_cast<double>(rounds));
			min_ms = round_avgs.front();
			max_ms = round_avgs.back();
			if (rounds % 2 == 1) {
				median_ms = round_avgs[rounds / 2];
			} else {
				median_ms = 0.5f * (round_avgs[rounds / 2 - 1] + round_avgs[rounds / 2]);
			}
		}

		std::printf(
			"[kw-run] PASS model=%s out_bytes=%zu avg_gpu=%.4f ms "
			"(%.1f us, median=%.4f ms, min=%.4f ms, max=%.4f ms, warmup=%d, iters=%d, rounds=%d)\n",
			model_dir.c_str(), host_out.size(), avg_ms, avg_ms * 1000.0f,
			median_ms, min_ms, max_ms, warmup, iters, rounds);
		cleanup();
		return 0;
	} catch (const std::exception& ex) {
		std::cerr << "[kw-run] ERROR: " << ex.what() << "\n";
		cleanup();
		return 1;
	}
}
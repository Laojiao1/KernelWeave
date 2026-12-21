#!/usr/bin/env python3
"""KernelWeave Python ctypes 零拷贝执行器：直接把 PyTorch CUDA Tensor 裸指针与流句柄传给 model.so。"""

import ctypes
import json
import pathlib
from typing import Dict, List, Optional, Sequence, Union

import torch

KW_ABI_VERSION = 2
# 与 include/KernelWeave/Common/ABI.h 中 KwStatus / KwDType 逐值一致。
KW_STATUS_NAMES = {
	0: "KW_OK",
	1: "KW_ERR_INVALID_ARG",
	2: "KW_ERR_UNSUPPORTED",
	3: "KW_ERR_WEIGHT_NOT_FOUND",
	4: "KW_ERR_CUDA",
}

STR_TO_KW_DTYPE = {
	"f32": 0,
	"f16": 1,
}

STR_TO_TORCH_DTYPE = {
	"f32": torch.float32,
	"f16": torch.float16,
}

STR_TO_ELEM_BYTES = {
	"f32": 4,
	"f16": 2,
}


class KwTensorDesc(ctypes.Structure):
	_fields_ = [
		("data", ctypes.c_void_p),
		("rank", ctypes.c_int32),
		("dtype", ctypes.c_int32),
		("sizes", ctypes.c_int64 * 4),
		("strides", ctypes.c_int64 * 4),
	]


class KwWeightEntry(ctypes.Structure):
	_fields_ = [
		("name", ctypes.c_char_p),
		("desc", KwTensorDesc),
	]


class KwWeightTable(ctypes.Structure):
	_fields_ = [
		("entries", ctypes.POINTER(KwWeightEntry)),
		("count", ctypes.c_int32),
	]


# 启动期硬校验结构体大小，防止与 C++ include/KernelWeave/Common/ABI.h 出现字节偏移漂移。
assert ctypes.sizeof(KwTensorDesc) == 80, f"KwTensorDesc size mismatch: {ctypes.sizeof(KwTensorDesc)}"
assert ctypes.sizeof(KwWeightEntry) == 88, f"KwWeightEntry size mismatch: {ctypes.sizeof(KwWeightEntry)}"
assert ctypes.sizeof(KwWeightTable) == 16, f"KwWeightTable size mismatch: {ctypes.sizeof(KwWeightTable)}"


def _make_tensor_desc(dev_ptr: int, dtype_str: str, shape: Sequence[int]) -> KwTensorDesc:
	rank = len(shape)
	if rank < 1 or rank > 4:
		raise ValueError(f"[kw_py_runner] Unsupported rank {rank}; ABI requires 1..4")
	desc = KwTensorDesc()
	desc.data = ctypes.c_void_p(dev_ptr)
	desc.rank = rank
	desc.dtype = STR_TO_KW_DTYPE[dtype_str]
	# 行主序连续步长（按元素个数计，与 ABI.h 严格一致）。
	stride = 1
	for i in range(rank - 1, -1, -1):
		dim = int(shape[i])
		desc.sizes[i] = dim
		desc.strides[i] = stride
		stride *= dim
	return desc


class KwModelRunner:
	"""加载 KernelWeave 编译产物（model.so + weights.bin/json），零拷贝执行 PyTorch CUDA Tensor。"""

	def __init__(self, model_dir: Union[str, pathlib.Path], device: Union[str, torch.device] = "cuda") -> None:
		self.model_dir = pathlib.Path(model_dir).resolve()
		dev = torch.device(device)
		if dev.type != "cuda":
			raise ValueError(f"[kw_py_runner] Only CUDA device is supported, got {dev}")
		if not torch.cuda.is_available():
			raise RuntimeError("[kw_py_runner] CUDA is not available in current PyTorch environment")
		# 归一化未带索引的 "cuda" -> "cuda:<current_device>"，避免 torch.device("cuda:0") != torch.device("cuda")。
		if dev.index is None:
			dev = torch.device("cuda", torch.cuda.current_device())
		self.device = dev

		manifest_path = self.model_dir / "weights.json"
		so_path = self.model_dir / "model.so"
		if not manifest_path.is_file() or not so_path.is_file():
			raise FileNotFoundError(f"[kw_py_runner] Incomplete model package under {self.model_dir}")

		self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
		abi_version = self.manifest.get("abi_version")
		if abi_version != KW_ABI_VERSION:
			raise RuntimeError(
				f"[kw_py_runner] Unsupported model ABI version {abi_version!r} "
				f"(runner expects {KW_ABI_VERSION}, please recompile model)"
			)
		self.memory_plan_mode: str = str(self.manifest.get("memory_plan_mode", "none"))
		self.workspace_bytes: int = int(self.manifest.get("workspace_bytes", 0))
		self.dynamic_allocs: int = int(self.manifest.get("dynamic_allocs", 0))
		if self.workspace_bytes < 0:
			raise ValueError(f"[kw_py_runner] Negative workspace_bytes: {self.workspace_bytes}")
		self.input_specs: List[Dict[str, object]] = self.manifest["inputs"]
		self.output_specs: List[Dict[str, object]] = self.manifest["outputs"]
		self.weight_specs: List[Dict[str, object]] = self.manifest["weights"]

		# 1. 一次性把 weights.bin 拷入单块 256B 对齐 GPU 缓冲，并持久持有 Tensor 引用防止被 GC 回收。
		blob_bytes = (self.model_dir / self.manifest["bin_file"]).read_bytes()
		self._weights_backing: Optional[torch.Tensor] = None
		self._weights_blob: Optional[torch.Tensor] = None
		base_ptr = 0
		if blob_bytes:
			total_len = len(blob_bytes)
			# 额外多留 256B 以便在任何分配器下都能切出严格 256B 对齐的起始设备指针。
			backing = torch.empty(total_len + 256, dtype=torch.uint8, device=self.device)
			pad = (-backing.data_ptr()) % 256
			gpu_blob = backing[pad : pad + total_len]
			host_u8 = torch.frombuffer(bytearray(blob_bytes), dtype=torch.uint8)
			gpu_blob.copy_(host_u8, non_blocking=False)
			base_ptr = gpu_blob.data_ptr()
			if base_ptr % 256 != 0:
				raise RuntimeError(f"[kw_py_runner] Internal error: weights base ptr {hex(base_ptr)} not 256B aligned")
			self._weights_backing = backing
			self._weights_blob = gpu_blob

		# 2. 构建持久存活的 KwWeightTable（同时持有 bytes 名称列表，防止 c_char_p 悬空）。
		n_weights = len(self.weight_specs)
		self._weight_name_bytes: List[bytes] = []
		self._weight_entries = (KwWeightEntry * n_weights)()
		for idx, w in enumerate(self.weight_specs):
			offset = int(w["offset"])
			nbytes = int(w["nbytes"])
			if offset < 0 or offset + nbytes > len(blob_bytes):
				raise RuntimeError(f"[kw_py_runner] Weight '{w['name']}' out of weights.bin bounds")
			dev_ptr = base_ptr + offset
			if dev_ptr % 256 != 0:
				raise RuntimeError(f"[kw_py_runner] Weight '{w['name']}' ptr {hex(dev_ptr)} is not 256B aligned")

			name_b = str(w["name"]).encode("utf-8")
			self._weight_name_bytes.append(name_b)
			self._weight_entries[idx].name = name_b
			self._weight_entries[idx].desc = _make_tensor_desc(dev_ptr, str(w["dtype"]), w["shape"])

		self._weight_table = KwWeightTable()
		self._weight_table.entries = self._weight_entries if n_weights > 0 else None
		self._weight_table.count = n_weights

		# 2b. 若静态显存规划要求 Workspace，则在加载期一次性预分配并切出严格 256B 对齐基址。
		self._workspace_backing: Optional[torch.Tensor] = None
		self._workspace_buf: Optional[torch.Tensor] = None
		self._workspace_ptr: int = 0
		if self.workspace_bytes > 0:
			ws_backing = torch.empty(self.workspace_bytes + 256, dtype=torch.uint8, device=self.device)
			ws_pad = (-ws_backing.data_ptr()) % 256
			ws_buf = ws_backing[ws_pad : ws_pad + self.workspace_bytes]
			ws_ptr = ws_buf.data_ptr()
			if ws_ptr % 256 != 0:
				raise RuntimeError(f"[kw_py_runner] Internal error: workspace ptr {hex(ws_ptr)} not 256B aligned")
			self._workspace_backing = ws_backing
			self._workspace_buf = ws_buf
			self._workspace_ptr = ws_ptr

		# 3. 加载 model.so（通过内置 RPATH 自动定位 libkernelweave_cuda_rt.so）并绑定 8 参数 C 入口签名。
		self._lib = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_LOCAL)
		self._forward_fn = self._lib.kw_model_forward
		self._forward_fn.argtypes = [
			ctypes.POINTER(KwTensorDesc),
			ctypes.c_int32,
			ctypes.POINTER(KwTensorDesc),
			ctypes.c_int32,
			ctypes.POINTER(KwWeightTable),
			ctypes.c_void_p,
			ctypes.c_int64,
			ctypes.c_void_p,
		]
		self._forward_fn.restype = ctypes.c_int32

		# 3. 加载 model.so（通过内置 RPATH 自动定位 libkernelweave_cuda_rt.so）并绑定 C 入口签名。
		self._lib = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_LOCAL)
		self._forward_fn = self._lib.kw_model_forward
		self._forward_fn.argtypes = [
			ctypes.POINTER(KwTensorDesc),
			ctypes.c_int32,
			ctypes.POINTER(KwTensorDesc),
			ctypes.c_int32,
			ctypes.POINTER(KwWeightTable),
			ctypes.c_void_p,
		]
		self._forward_fn.restype = ctypes.c_int32

	def _validate_tensor(self, tensor: torch.Tensor, spec: Dict[str, object], role: str) -> None:
		if not isinstance(tensor, torch.Tensor):
			raise TypeError(f"[kw_py_runner] {role} must be a torch.Tensor, got {type(tensor).__name__}")
		if not tensor.is_cuda:
			raise ValueError(f"[kw_py_runner] {role} must be on CUDA device (got {tensor.device})")
		if tensor.device != self.device:
			raise ValueError(f"[kw_py_runner] {role} device {tensor.device} != runner device {self.device}")
		if not tensor.is_contiguous():
			raise ValueError(f"[kw_py_runner] {role} must be contiguous in memory")
		expected_shape = [int(d) for d in spec["shape"]]
		if list(tensor.shape) != expected_shape:
			raise ValueError(
				f"[kw_py_runner] {role} shape mismatch: got {list(tensor.shape)}, expected {expected_shape}"
			)
		dtype_str = str(spec["dtype"])
		expected_dtype = STR_TO_TORCH_DTYPE[dtype_str]
		if tensor.dtype != expected_dtype:
			raise ValueError(
				f"[kw_py_runner] {role} dtype mismatch: got {tensor.dtype}, expected {expected_dtype}"
			)
		elem_bytes = STR_TO_ELEM_BYTES[dtype_str]
		if tensor.data_ptr() % elem_bytes != 0:
			raise ValueError(f"[kw_py_runner] {role} data_ptr is not {elem_bytes}B aligned")

	def run(
		self,
		inputs: Union[torch.Tensor, Sequence[torch.Tensor]],
		outputs: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]] = None,
		stream: Optional[torch.cuda.Stream] = None,
		sync: bool = True,
	) -> Union[torch.Tensor, List[torch.Tensor]]:
		"""零拷贝在当前（或指定）CUDA 流上执行 model.so，默认同步当前流以确保张量生命周期安全。"""
		in_list = [inputs] if isinstance(inputs, torch.Tensor) else list(inputs)
		if len(in_list) != len(self.input_specs):
			raise ValueError(
				f"[kw_py_runner] Input count mismatch: got {len(in_list)}, expected {len(self.input_specs)}"
			)

		in_descs = (KwTensorDesc * len(in_list))()
		for i, (t, spec) in enumerate(zip(in_list, self.input_specs)):
			self._validate_tensor(t, spec, f"input[{i}]")
			in_descs[i] = _make_tensor_desc(t.data_ptr(), str(spec["dtype"]), spec["shape"])

		if outputs is None:
			out_list = [
				torch.empty(
					[int(d) for d in spec["shape"]],
					dtype=STR_TO_TORCH_DTYPE[str(spec["dtype"])],
					device=self.device,
				)
				for spec in self.output_specs
			]
		else:
			out_list = [outputs] if isinstance(outputs, torch.Tensor) else list(outputs)
			if len(out_list) != len(self.output_specs):
				raise ValueError(
					f"[kw_py_runner] Output count mismatch: got {len(out_list)}, expected {len(self.output_specs)}"
				)

		out_descs = (KwTensorDesc * len(out_list))()
		for j, (t, spec) in enumerate(zip(out_list, self.output_specs)):
			self._validate_tensor(t, spec, f"output[{j}]")
			out_descs[j] = _make_tensor_desc(t.data_ptr(), str(spec["dtype"]), spec["shape"])

		stream_obj = stream if stream is not None else torch.cuda.current_stream(self.device)
		status = int(
			self._forward_fn(
				in_descs,
				len(in_list),
				out_descs,
				len(out_list),
				ctypes.byref(self._weight_table),
				ctypes.c_void_p(self._workspace_ptr),
				ctypes.c_int64(self.workspace_bytes),
				ctypes.c_void_p(stream_obj.cuda_stream),
			)
		)
		if sync:
			# 在异步入队完成后同步该流，保证输入/输出 Tensor 与描述符在 GPU 读完写完前不被提前释放。
			stream_obj.synchronize()

		if status != 0:
			status_name = KW_STATUS_NAMES.get(status, f"UNKNOWN({status})")
			raise RuntimeError(f"[kw_py_runner] kw_model_forward failed: {status_name} ({status})")

		return out_list[0] if len(out_list) == 1 else out_list
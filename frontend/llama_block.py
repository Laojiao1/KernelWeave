#!/usr/bin/env python3
"""KernelWeave V4.0 Mini-LLaMA 参考与适配模块（FX 静态追踪基线与分层容差定义）。"""

from typing import Dict

import torch
import torch.fx
import torch.nn as nn
import torch.nn.functional as F


# V4 第一阶段默认 Mini-LLaMA Block 超参，head_dim=64 直接对齐自研 Tensor Core Attention 与 Stories42M。
V4_DEFAULT_CONFIG: Dict[str, object] = {
	"hidden_size": 512,
	"num_heads": 8,
	"head_dim": 64,
	"intermediate_size": 1408,
	"rms_norm_eps": 1e-5,
	"rope_theta": 10000.0,
}

# 分层数值验收基线：当前 V4.0 仅实际启用 v4_0_ref_parity；其余逐算子/整层/八层门槛为预先锁定的目标阈值，
# 待对应 KW 实现落地后再逐项验证。所有阶段均额外强制检查输出全有限（无 NaN / Inf）。
# 注意：FP16 中 +0.0 与 -0.0 会通过 atol=0, rtol=0 比较但底层比特不同，因此要求逐比特一致的用例须直接比较 uint8 原始字节视图。
V4_TOLERANCE_BASELINE: Dict[str, Dict[str, float]] = {
	"v4_0_ref_parity": {"atol": 1e-3, "rtol": 1e-3},
	"per_op_view_transpose": {"atol": 0.0, "rtol": 0.0},
	"per_op_fp16_elemwise_fused_vs_unfused": {"atol": 0.0, "rtol": 0.0},
	"per_op_fp16_elemwise_vs_torch": {"atol": 1e-3, "rtol": 1e-3},
	"per_op_fp16_linear": {"atol": 2e-3, "rtol": 2e-3},
	"per_op_fp16_rmsnorm": {"atol": 2e-3, "rtol": 2e-3},
	"per_op_fp16_rope": {"atol": 2e-3, "rtol": 2e-3},
	"per_op_fp16_attention_cuda_core": {"atol": 2e-3, "rtol": 2e-3},
	# Tensor Core Attention 在 PV 乘前将概率 tile 转为 FP16，容差与 OperatorEngine/tests/test_attention.py 对齐。
	"per_op_fp16_attention_wmma": {"atol": 2e-2, "rtol": 2e-2},
	"single_layer_block_fp16": {"atol": 2e-2, "rtol": 2e-2},
	"eight_layer_logits_fp32": {"atol": 5e-2, "rtol": 5e-2},
}


class RMSNorm(nn.Module):
	"""FP32 计算均方根（不减均值），再按源输入 dtype 恢复输出。"""

	def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
		super().__init__()
		if hidden_size <= 0:
			raise ValueError(f"RMSNorm hidden_size must be positive, got {hidden_size}")
		if eps <= 0.0:
			raise ValueError(f"RMSNorm eps must be positive, got {eps}")
		self.hidden_size = int(hidden_size)
		self.eps = float(eps)
		self.weight = nn.Parameter(torch.ones(self.hidden_size))

	def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
		input_dtype = hidden_states.dtype
		x_fp32 = hidden_states.float()
		mean_sq = x_fp32.pow(2).mean(dim=-1, keepdim=True)
		normalized = x_fp32 * torch.rsqrt(mean_sq + self.eps)
		return (normalized * self.weight.float()).to(input_dtype)


class RotaryEmbedding(nn.Module):
	"""单张量 RoPE 叶子模块，保留高级语义并兼容未来 GQA 不同 Q/K 头数。"""

	def __init__(
		self,
		head_dim: int,
		theta: float = 10000.0,
		pos_offset: int = 0,
		interleaved: bool = True,
	) -> None:
		super().__init__()
		if head_dim <= 0 or head_dim % 2 != 0:
			raise ValueError(f"RotaryEmbedding head_dim must be a positive even integer, got {head_dim}")
		if theta <= 0.0:
			raise ValueError(f"RotaryEmbedding theta must be positive, got {theta}")
		if pos_offset < 0:
			raise ValueError(f"RotaryEmbedding pos_offset must be non-negative, got {pos_offset}")
		# V4 锁定与 OperatorEngine / llama2.c 一致的相邻偶奇通道配对，不混入 rotate_half 变体。
		if not interleaved:
			raise NotImplementedError("RotaryEmbedding V4 only supports interleaved=True adjacent-pair layout")
		self.head_dim = int(head_dim)
		self.theta = float(theta)
		self.pos_offset = int(pos_offset)
		self.interleaved = bool(interleaved)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		if x.dim() != 4:
			raise ValueError(f"RotaryEmbedding expects 4D tensor [B, H, S, D], got shape {tuple(x.shape)}")
		if x.shape[-1] != self.head_dim:
			raise ValueError(
				f"RotaryEmbedding head_dim mismatch: expected {self.head_dim}, got {x.shape[-1]}"
			)

		seq_len = x.shape[-2]
		positions = torch.arange(
			self.pos_offset, self.pos_offset + seq_len, device=x.device, dtype=torch.float32
		)
		dim_indices = torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32)
		inv_freq = 1.0 / (self.theta ** (dim_indices / self.head_dim))
		freqs = torch.outer(positions, inv_freq)

		# 角度与旋转全程在 FP32 域完成，避免低精度三角函数和累加引入额外漂移。
		cos = freqs.cos()[None, None, :, :]
		sin = freqs.sin()[None, None, :, :]

		even = x[..., 0::2].float()
		odd = x[..., 1::2].float()
		rotated_even = even * cos - odd * sin
		rotated_odd = even * sin + odd * cos
		return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2).to(x.dtype)


class AdaptedMiniLlamaBlock(nn.Module):
	"""面向 KernelWeave FX 静态追踪的 Pre-Norm Causal Decoder Block。"""

	def __init__(
		self,
		batch_size: int,
		seq_len: int,
		hidden_size: int = 512,
		num_heads: int = 8,
		intermediate_size: int = 1408,
		rms_norm_eps: float = 1e-5,
		rope_theta: float = 10000.0,
	) -> None:
		super().__init__()
		if batch_size <= 0 or seq_len <= 0:
			raise ValueError(f"batch_size and seq_len must be positive, got ({batch_size}, {seq_len})")
		if hidden_size <= 0 or num_heads <= 0 or intermediate_size <= 0:
			raise ValueError("hidden_size, num_heads, and intermediate_size must be positive")
		if hidden_size % num_heads != 0:
			raise ValueError(
				f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
			)

		head_dim = hidden_size // num_heads
		if head_dim not in (64, 128):
			raise ValueError(f"V4 Mini-LLaMA Block only supports head_dim in (64, 128), got {head_dim}")

		self.batch_size = int(batch_size)
		self.seq_len = int(seq_len)
		self.hidden_size = int(hidden_size)
		self.num_heads = int(num_heads)
		self.head_dim = int(head_dim)
		self.intermediate_size = int(intermediate_size)
		self.rms_norm_eps = float(rms_norm_eps)
		self.rope_theta = float(rope_theta)
		# 静态输入契约：既在真实张量 forward 入口拦截错位/广播，也由 trace_fx_module 透传给 GraphModule 与导出器。
		self.expected_input_shape = (self.batch_size, self.seq_len, self.hidden_size)
		self.kw_expected_input_shapes = (self.expected_input_shape,)

		# 拆开 Q/K/V 避免引入 split 算子，同时直接对齐 llama2.c Stories42M 的 wq/wk/wv 布局。
		self.input_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
		self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
		self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
		self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
		self.rope = RotaryEmbedding(self.head_dim, theta=self.rope_theta, pos_offset=0, interleaved=True)
		self.output_projection = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

		self.post_attention_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
		self.gate_projection = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
		self.up_projection = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
		self.down_projection = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

	def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
		# 真实张量执行期强制校验静态输入契约，避免元素总数相等时的 reshape 误解释或残差广播静默算错；
		# FX 符号追踪期输入为 Proxy，跳过该检查以保持静态图内零控制流。
		if not isinstance(hidden_states, torch.fx.Proxy):
			if tuple(hidden_states.shape) != self.expected_input_shape:
				raise ValueError(
					f"AdaptedMiniLlamaBlock expects static input shape {self.expected_input_shape}, "
					f"got {tuple(hidden_states.shape)}"
				)
		residual = hidden_states
		normalized = self.input_norm(hidden_states)

		q = self.q_proj(normalized)
		k = self.k_proj(normalized)
		v = self.v_proj(normalized)

		q = q.reshape(self.batch_size, self.seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
		k = k.reshape(self.batch_size, self.seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
		v = v.reshape(self.batch_size, self.seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

		q = self.rope(q)
		k = self.rope(k)

		attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
		attn_out = attn_out.transpose(1, 2).contiguous().reshape(
			self.batch_size, self.seq_len, self.hidden_size
		)
		hidden_states = residual + self.output_projection(attn_out)

		residual = hidden_states
		normalized = self.post_attention_norm(hidden_states)
		gate = self.gate_projection(normalized)
		up = self.up_projection(normalized)
		gated = F.silu(gate) * up
		hidden_states = residual + self.down_projection(gated)
		return hidden_states

	@torch.no_grad()
	def copy_weights_from(self, ref_block: nn.Module) -> None:
		"""从 TorchTransformerBlock 兼容模型拷贝全部权重并拆分合并的 QKV 投影。"""
		qkv_w = ref_block.qkv_projection.weight.detach()
		expected_qkv_shape = (3 * self.hidden_size, self.hidden_size)
		if tuple(qkv_w.shape) != expected_qkv_shape:
			raise ValueError(
				f"Unexpected qkv_projection weight shape: expected {expected_qkv_shape}, got {tuple(qkv_w.shape)}"
			)
		q_w, k_w, v_w = qkv_w.split(self.hidden_size, dim=0)

		self.input_norm.weight.copy_(ref_block.input_norm.weight.detach())
		self.q_proj.weight.copy_(q_w.contiguous())
		self.k_proj.weight.copy_(k_w.contiguous())
		self.v_proj.weight.copy_(v_w.contiguous())
		self.output_projection.weight.copy_(ref_block.output_projection.weight.detach())

		self.post_attention_norm.weight.copy_(ref_block.post_attention_norm.weight.detach())
		self.gate_projection.weight.copy_(ref_block.gate_projection.weight.detach())
		self.up_projection.weight.copy_(ref_block.up_projection.weight.detach())
		self.down_projection.weight.copy_(ref_block.down_projection.weight.detach())

	@classmethod
	def from_torch_transformer_block(
		cls,
		ref_block: nn.Module,
		batch_size: int,
		seq_len: int,
	) -> "AdaptedMiniLlamaBlock":
		ref_param = next(ref_block.parameters())
		adapted = cls(
			batch_size=batch_size,
			seq_len=seq_len,
			hidden_size=ref_block.hidden_size,
			num_heads=ref_block.num_heads,
			intermediate_size=ref_block.gate_projection.out_features,
			rms_norm_eps=ref_block.input_norm.eps,
			rope_theta=ref_block.rope_theta,
		).to(device=ref_param.device, dtype=ref_param.dtype)
		adapted.copy_weights_from(ref_block)
		adapted.eval()
		return adapted

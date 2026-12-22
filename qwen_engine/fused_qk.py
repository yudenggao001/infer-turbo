"""Fused interleaved Q/gate, K, V and partial text RoPE for Qwen TP4."""

import torch


def rope_cache(layout):
    if getattr(layout, "qk_cache", None) is None:
        # Our regular partial rotary path has two copies of each half.
        layout.qk_cache = torch.cat((layout.cos[:, :32], layout.sin[:, :32]), dim=-1)
    return layout.qk_cache


class FusedQK:
    def __init__(self, attn, weights, path, mode):
        if (
            mode not in ("decode", "all")
            or attn.d != 256
            or attn.heads != 6
            or attn.kv != 1
            or weights.device.type != "npu"
            or weights.dtype != torch.bfloat16
            or weights.cfg.rotary_dim != 64
            or weights.cfg.q4
        ):
            raise ValueError(
                "QWEN_QK_ROPE expects decode/all, NPU BF16 Qwen3.x with local Q/KV 6/1 and dimensions 256/64"
            )
        from infer_ops.ops.attention import split_qkv_rmsnorm_rope

        # The device op adds 1 in FP32 internally. Feed the raw checkpoint
        # deltas, not the pre-scaled and re-rounded RMS weights.
        self.q = weights.tensor(path + "q_norm.weight").contiguous()
        self.k = weights.tensor(path + "k_norm.weight").contiguous()
        self.eps = attn.qnorm.eps
        self.op = split_qkv_rmsnorm_rope
        self.cache = rope_cache(attn.layout)
        self.prefill = mode == "all"

    def __call__(self, qkv, positions):
        rows = qkv.reshape(-1, 3584).contiguous()
        q, k, v, g = self.op(
            rows, self.q, self.k, self.cache, positions.flatten().contiguous(), self.eps, 6, 1
        )
        dims = (*qkv.shape[:2], -1, 256)
        return q.view(dims), k.view(dims), v.view(dims), g.view(dims)

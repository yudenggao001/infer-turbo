"""Read only the text tower, slice on the host and pack local projections once."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

from .linear import linear, pack_weight


def config(model):
    path = Path(model)
    base = json.loads((path / "config.json").read_text(encoding="utf-8"))
    data = base.get("text_config", base).copy()
    family = data.get("model_type", base.get("model_type", "")).removesuffix("_text")
    if family not in {"qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_moe", "qwen4_exp"}:
        raise ValueError(f"Unknown architecture {family!r}. Use the checkpoint text_config.")
    data["q4"] = family.startswith("qwen4")
    if (
        data.get("attention_bias")
        or data.get("hidden_act", "silu") not in ("silu", "swish")
        or not data.get("attn_output_gate", True)
    ):
        raise ValueError("Only bias-free gated Qwen attention and SwiGLU are supported")
    if data.get("output_gate_type") not in (None, "silu", "swish", "sigmoid"):
        raise ValueError("Unsupported GDN gate")
    interval = data.get("full_attention_interval", 4)
    types = data.get("layer_types") or [
        "full_attention" if (i + 1) % interval == 0 else "linear_attention"
        for i in range(data["num_hidden_layers"])
    ]
    if len(types) != data["num_hidden_layers"] or set(types) - {
        "linear_attention",
        "full_attention",
        "indexed_attention",
    }:
        raise ValueError("Unexpected decoder layout")
    data["layer_types"] = types
    rope = data.get("rope_parameters") or {}
    if rope.get("rope_type", "default") != "default" or data.get("rope_scaling"):
        raise ValueError("Scaled RoPE requires a separate implementation")
    data["theta"] = rope.get("rope_theta", data.get("rope_theta", 10000000))
    data["rotary_dim"] = int(
        data["head_dim"]
        * rope.get("partial_rotary_factor", data.get("partial_rotary_factor", 0.25))
    )
    if not 0 < data["rotary_dim"] <= data["head_dim"] or data["rotary_dim"] % 2:
        raise ValueError("Invalid partial rotary dimension")
    gen = path / "generation_config.json"
    eos = (json.loads(gen.read_text(encoding="utf-8")) if gen.exists() else {}).get(
        "eos_token_id", data.get("eos_token_id")
    )
    data["stop_ids"] = frozenset(eos if isinstance(eos, list) else ([] if eos is None else [eos]))
    data["ple_layer_ids"] = data.get("ple_layer_ids") or []
    data["ple_embed_dim"] = data.get("ple_embed_dim") or data["hidden_size"]
    defaults = {
        "hc_count": 4,
        "hc_lowrank": 320,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 20000000,
        "make_ngram_vocab_size_divisible_by": 128,
        "seed": 1234,
        "split_ngram_parts": 512,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 256,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "num_experts": 0,
    }
    return SimpleNamespace(**(defaults | data))


def shard(x, axis, rank, tp, parts=None):
    """Split each logical section separately, e.g. Q/K/V with unequal widths."""
    if tp == 1:
        return x
    if parts:
        return torch.cat([shard(p, axis, rank, tp) for p in x.split(parts, axis)], dim=axis)
    n, r = divmod(x.size(axis), tp)
    if r or n == 0:
        raise ValueError(f"Cannot partition {tuple(x.shape)} along {axis} over {tp} ranks")
    return x.narrow(axis, rank * n, n)


def packed_projection(mode, shape, name, full_gdn):
    """Only apply the custom layout to supported TP4 dense projections."""
    if mode not in ("0", "1", "mlp"):
        raise ValueError("QWEN_W8A8_PACKED must be 0, 1 or mlp")
    if mode == "0":
        return False
    if name.endswith((".mlp.gate_proj", ".mlp.down_proj")):
        return shape in ((8704, 5120), (5120, 4352))
    if mode == "mlp":
        return False
    if name.endswith(".linear_attn.in_proj_qkv"):
        return shape == (4096, 5120) and not full_gdn
    if name.endswith((".self_attn.o_proj", ".self_attn.q_proj")):
        return shape in ((5120, 1536), (3584, 5120))
    return False


class Projection:
    def __init__(self, weight, scale=None, nz=True, *, packed=False):
        self.packed_mm = None
        if packed:
            from infer_ops.ops.quant import pack_w8a8_weight, w8a8_quant_matmul

            self.weight = pack_w8a8_weight(weight)
            self.packed_mm = w8a8_quant_matmul
        else:
            self.weight = pack_weight(weight, nz=nz)
        self.scale = scale

    def __call__(self, x):
        if self.packed_mm is not None:
            import torch_npu

            rows = x.reshape(-1, x.size(-1)).contiguous()
            q, step = torch_npu.npu_dynamic_quant(rows, dst_type=torch.int8)
            y = self.from_quant(q, step, x.dtype)
            return y.reshape(*x.shape[:-1], self.scale.numel())
        return linear(x, self.weight, self.scale)

    def from_quant(self, q, step, dtype):
        """Consume per-token W8A8 input from a local or a fused quantizer."""
        if self.scale is None:
            raise ValueError("Prequantized input requires W8A8 weights")
        if self.packed_mm is not None:
            if dtype != torch.bfloat16:
                raise ValueError("Packed W8A8 needs BF16 output")
            return self.packed_mm(q, self.weight, self.scale, step.reshape(-1))
        import torch_npu

        return torch_npu.npu_quant_matmul(
            q, self.weight.t(), self.scale, pertoken_scale=step.reshape(-1), output_dtype=dtype
        )

    @torch.no_grad()
    def proposal_head(self, *, nz=True):
        """Optionally prequantize this rank's vocabulary for drafting only."""
        if os.getenv("QWEN_MTP_INT8", "0") != "1" or self.scale is not None:
            return self
        weight = self.weight
        npu = weight.device.type == "npu"
        if npu:
            import torch_npu

        codes = torch.empty_like(weight, dtype=torch.int8)
        scales = torch.empty(
            weight.size(0), device=weight.device, dtype=torch.bfloat16 if npu else torch.float32
        )
        # Each vocabulary row is one output channel. Bound scratch space and
        # never modify the floating target head, including tied embeddings.
        for start in range(0, weight.size(0), 4096):
            rows = slice(start, start + 4096)
            if npu:
                q, step = torch_npu.npu_dynamic_quant(
                    weight[rows].contiguous(), dst_type=torch.int8
                )
            else:
                block = weight[rows].float()
                step = block.abs().amax(-1) / 127
                step = torch.where(step == 0, 1.0, step)
                q = (block / step[:, None]).round().clamp(-127, 127).to(torch.int8)
            codes[rows].copy_(q)
            scales[rows].copy_(step.flatten())
            del q, step
        if npu:
            # Release [vocab/TP, hidden] storage before the optional NZ cast.
            # pack_weight sees a contiguous transpose and can reuse it directly.
            codes = codes.t().contiguous().t()
        return Projection(codes, scales, nz=nz)


class Weights:
    def __init__(self, model, device, dtype, rank=0, tp=1, nz=True):
        self.cfg = c = config(model)
        self.rank, self.tp, self.device, self.dtype, self.nz = (
            rank,
            tp,
            torch.device(device),
            dtype,
            nz,
        )
        if not 0 <= rank < tp or any(
            n % tp
            for n in [
                c.num_attention_heads,
                c.linear_num_key_heads,
                c.linear_num_value_heads,
                c.vocab_size,
            ]
        ):
            raise ValueError("TP must divide Q, GDN heads and vocab_size")
        kv = c.num_key_value_heads
        if c.num_attention_heads % kv or (max(tp, kv) % min(tp, kv)):
            raise ValueError("KV heads must shard or replicate evenly")
        self.files = {}
        for file in sorted(Path(model).glob("*.safetensors")):
            f = safe_open(file, framework="pt", device="cpu")
            for key in f.keys():  # noqa: SIM118 - safe_open is not a mapping
                name = key.removeprefix("model.").removeprefix("language_model.")
                if name.startswith("visual."):
                    continue
                if name in self.files:
                    raise ValueError(f"Duplicate weight {name}")
                self.files[name] = (f, key)
        self.names = self.files.keys()
        if not self.files:
            raise FileNotFoundError(f"No safetensors in {model}")

    def raw(self, name):
        f, key = self.files[name]
        return f.get_tensor(key)

    def tensor(self, name, dtype=None, *, device=None):
        t = self.raw(name)
        if t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"Expected floating tensor {name}, got {t.dtype}")
        return t.to(device=device or self.device, dtype=dtype or self.dtype)

    def part(self, t, axis=0, parts=None, kv=False):
        tp = min(self.tp, self.cfg.num_key_value_heads) if kv else self.tp
        return shard(t, axis, self.rank // (self.tp // tp), tp, parts)

    def matrix(self, name, axis=None, parts=None, kv=False):
        t = self.raw(name + ".weight")
        if t.ndim != 2:
            raise ValueError(name)
        scale = None
        if t.dtype == torch.int8:
            if any(
                name + "." + key in self.names
                for key in ("input_scale", "input_offset", "quant_bias", "deq_scale")
            ):
                raise ValueError(f"Static W8A8 is unsupported: {name}")
            scale = self.raw(name + ".weight_scale").flatten()
            if scale.numel() != len(t) or not (torch.isfinite(scale) & (scale > 0)).all():
                raise ValueError(f"Invalid per-output scales for {name}")
            offset = name + ".weight_offset"
            if offset in self.names and torch.count_nonzero(self.raw(offset)):
                raise ValueError(f"Asymmetric W8A8 is unsupported: {name}")
            if axis == 0:
                scale = self.part(scale, 0, parts, kv)
        elif (
            t.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or name + ".weight_scale" in self.names
        ):
            raise ValueError(f"Unsupported quantization for {name}")
        if axis is not None:
            t = self.part(t, axis, parts, kv)
        return t, scale

    def project(self, *matrices):
        """Merge output channels for projections with matching input and precision."""
        pairs = [self.matrix(*m) for m in matrices]
        if len({t.dtype for t, _ in pairs}) > 1:
            raise ValueError(f"Mixed quantization in fused projection {matrices}")

        def join(xs):
            return xs[0] if len(xs) == 1 else torch.cat(xs, 0)

        weight = join([t for t, _ in pairs]).contiguous()
        scale = None
        packed = False
        if pairs[0][1] is not None:
            scale = join([s for _, s in pairs]).to(
                self.device, torch.bfloat16 if self.device.type == "npu" else torch.float32
            )
            if self.device.type == "npu" and self.dtype == torch.bfloat16 and self.tp == 4:
                packed = packed_projection(
                    os.getenv("QWEN_W8A8_PACKED", "0"),
                    tuple(weight.shape),
                    matrices[0][0],
                    os.getenv("QWEN_GDN_FULL") == "1",
                )
        return Projection(
            weight.to(self.device, torch.int8 if scale is not None else self.dtype),
            scale,
            self.nz,
            packed=packed,
        )

    def proposal_prefix(self, name, count):
        """Shard a smaller candidate vocabulary separately from the target."""
        if not 0 < count <= self.cfg.vocab_size or count % self.tp:
            raise ValueError("QWEN_MTP_VOCAB must fit vocab_size and divide evenly across TP")
        # Slicing each rank's existing projection would leave gaps in the IDs
        # and could read a packed weight as a dense tensor. Slice on the host.
        weight, scale = self.matrix(name)
        rows = self.part(weight[:count]).contiguous()
        if scale is not None:
            scale = self.part(scale[:count]).to(
                self.device, torch.bfloat16 if self.device.type == "npu" else torch.float32
            )
        local = rows.to(self.device, torch.int8 if scale is not None else self.dtype)
        return Projection(local, scale, self.nz).proposal_head(nz=self.nz)

    def experts(self, p):
        c = self.cfg
        mid = c.moe_intermediate_size
        if p + "gate_up_proj" in self.names:
            up = self.part(self.raw(p + "gate_up_proj"), 1, (mid, mid))
            down = self.part(self.raw(p + "down_proj"), 2)
            if (
                up.dtype not in (torch.float16, torch.float32, torch.bfloat16)
                or up.dtype != down.dtype
            ):
                raise ValueError("Packed experts require floating weights")
            return (
                pack_weight(up.to(self.device, self.dtype).contiguous()),
                pack_weight(down.to(self.device, self.dtype).contiguous()),
                None,
                None,
            )

        # Separate ModelSlim / HF expert matrices. Build one layer at a time.
        def stack(names, axis):
            groups = [
                [self.matrix(f"{p}{i}.{name}", axis) for name in names]
                for i in range(c.num_experts)
            ]
            kinds = {t.dtype for row in groups for t, _ in row}
            if len(kinds) != 1:
                raise ValueError("All experts must have the same precision")

            def collect(idx, dtype):
                return torch.stack([torch.cat([m[idx] for m in row]) for row in groups]).to(
                    self.device, dtype
                )

            quant = kinds == {torch.int8}
            return pack_weight(
                collect(0, torch.int8 if quant else self.dtype), nz=self.nz
            ), collect(1, self.dtype) if quant else None

        up, s1 = stack(["gate_proj", "up_proj"], 0)
        down, s2 = stack(["down_proj"], 1)
        return up, down, s1, s2

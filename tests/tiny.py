"""Generate a deterministic hybrid checkpoint without downloading model assets."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers


def tiny(path, *, quant=False, mtp=False, moe=False, kv=1, seed=123):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3_5_moe_text" if moe else "qwen3_5_text",
        "vocab_size": 128,
        "eos_token_id": 2,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_attention_heads": 4,
        "num_key_value_heads": kv,
        "head_dim": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.5},
        "layer_types": ["linear_attention", "full_attention"],
        "num_hidden_layers": 2,
        "max_position_embeddings": 8192,
        "mtp_num_hidden_layers": int(mtp),
    }
    if moe:
        cfg.update(
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=12,
            shared_expert_intermediate_size=24,
        )
    (path / "config.json").write_text(json.dumps({"text_config": cfg}), encoding="utf-8")
    tokens = ["[UNK]", "[BOS]", "[EOS]"] + [f"t{i}" for i in range(3, 128)]
    tokenizer = Tokenizer(
        models.WordLevel({t: i for i, t in enumerate(tokens)}, unk_token=tokens[0])
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(tokens[:3])
    tokenizer.save(str(path / "tokenizer.json"))

    rng = torch.Generator().manual_seed(seed)
    weights = {}

    def rand(*shape):
        return torch.randn(*shape, generator=rng) * 0.075

    def add(name, out, width=16, *, floating=False):
        value = rand(out, width)
        if quant and not floating:
            scale = value.abs().amax(1, keepdim=True) / 127
            weights[name + ".weight_scale"] = scale
            weights[name + ".weight_offset"] = torch.zeros_like(scale)
            value = (value / scale).round().to(torch.int8)
        weights[name + ".weight"] = value

    def mlp(prefix, width):
        add(prefix + "gate_proj", width)
        add(prefix + "up_proj", width)
        add(prefix + "down_proj", 16, width)

    def layer(prefix, *, delta=False):
        for name in ("input_layernorm", "post_attention_layernorm"):
            weights[prefix + name + ".weight"] = rand(16)
        if delta:
            p = prefix + "linear_attn."
            add(p + "in_proj_qkv", 32)
            add(p + "in_proj_z", 16)
            for name in ("in_proj_a", "in_proj_b"):
                add(p + name, 4, floating=True)
            add(p + "out_proj", 16, floating=True)
            weights[p + "conv1d.weight"] = rand(32, 1, 4)
            weights[p + "A_log"] = rand(4)
            weights[p + "dt_bias"] = rand(4)
            weights[p + "norm.weight"] = 1 + rand(4)
        else:
            p = prefix + "self_attn."
            add(p + "q_proj", 32)
            add(p + "k_proj", kv * 4)
            add(p + "v_proj", kv * 4)
            add(p + "o_proj", 16)
            for name in ("q_norm", "k_norm"):
                weights[p + name + ".weight"] = rand(4)
        p = prefix + "mlp."
        if moe:
            add(p + "gate", 4, floating=True)
            add(p + "shared_expert_gate", 1, floating=True)
            for i in range(4):
                mlp(p + f"experts.{i}.", 12)
            p += "shared_expert."
        mlp(p, 24)

    add("embed_tokens", 128, floating=True)
    add("lm_head", 128, floating=True)
    layer("layers.0.", delta=True)
    layer("layers.1.")
    weights["norm.weight"] = rand(16)
    if mtp:
        add("mtp.fc", 16, 32, floating=True)
        for name in ("norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"):
            weights["mtp." + name + ".weight"] = rand(16)
        layer("mtp.layers.0.")
    save_file(weights, path / "model.safetensors")
    return path

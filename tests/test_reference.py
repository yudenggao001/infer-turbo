"""Optional end-to-end parity with independently initialized Transformers towers."""

import json

import pytest
import torch
from safetensors.torch import save_file

from qwen_engine.attention import Batch
from qwen_engine.model import Model, Runner

hf = pytest.importorskip("transformers", minversion="5.27.1")


@pytest.mark.parametrize("family", ["Qwen3_5", "Qwen3_5Moe", "Qwen4", "Qwen4Moe"])
@torch.inference_mode()
def test_checkpoint(tmp_path, family):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    four = "4" in family
    moe = "Moe" in family
    settings = {
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "vocab_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "max_position_embeddings": 256,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000,
            "partial_rotary_factor": 0.5,
        },
        "layer_types": ["linear_attention", "indexed_attention" if four else "full_attention"],
        "eos_token_id": 125,
    }
    if moe:
        settings.update(
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=12,
            shared_expert_intermediate_size=12,
        )
    else:
        settings["intermediate_size"] = 48
    if four:
        settings.update(
            hc_count=2,
            hc_lowrank=4,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=8,
            indexer_budget=8,
            indexer_compress_ratio=4,
        )
        if moe:
            settings.update(
                ple_layer_ids=[1],
                ple_embed_dim=16,
                heads_per_ngram=2,
                ngram_vocab_size_base=53,
                split_ngram_parts=1,
            )
    c = getattr(hf, family + "TextConfig")(**settings)
    c._attn_implementation = "eager"
    ref = getattr(hf, family + "ForCausalLM")(c).eval()
    (tmp_path / "config.json").write_text(json.dumps({"text_config": c.to_dict()}))
    save_file(ref.state_dict(), tmp_path / "model.safetensors")
    m = Model(tmp_path, slots=2, max_length=256)
    x = torch.randint(1, 90, (2, 25))
    expected = ref(input_ids=x, use_cache=False).logits
    parts = []
    for start, end in [(0, 7), (7, 24), (24, 25)]:
        b = Batch(m.layout, x[:, start:end], [1, 0], [start, start])
        parts.append(m.head(m.forward(b)))
    actual = torch.cat(parts, 1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    runner = Runner(m)
    assert runner.prefill([0], x[:1], [0]) == [[expected[0, -1].argmax().item()]]

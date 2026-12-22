import json

import pytest
import torch
from safetensors.torch import save_file

from qwen_engine.qwen4 import PLE, Hyper, _Table
from qwen_engine.weights import Weights

TABLE = "ple.ple_embedding.ngram_embedding."


@pytest.fixture
def checkpoint(tmp_path):
    cfg = {
        "model_type": "qwen4_moe_text",
        "hidden_size": 8,
        "head_dim": 8,
        "vocab_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "hc_count": 3,
        "hc_lowrank": 4,
        "ple_layer_ids": [1, 2],
        "heads_per_ngram": 2,
        "ngram_size": 3,
        "ngram_vocab_size_base": 17,
        "make_ngram_vocab_size_divisible_by": 16,
        "split_ngram_parts": 12,
        "eos_token_id": [3, 9],
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    rng = torch.Generator().manual_seed(127)
    shapes = {
        "hyper.input_mix_weight_down": (4, 24),
        "hyper.input_mix_weight_up": (24, 4),
        "hyper.block_inject_weight": (3, 24),
        "hyper.hc_norm": (24,),
        "ple.norm_conv": (24,),
        "ple.norm_key": (24,),
        "ple.norm_query": (24,),
        "ple.conv1d": (24, 1, 4),
        "ple.key_proj": (24, 8),
        "ple.value_proj": (8, 8),
        TABLE.rstrip("."): (160, 2),
    }
    weights = {k + ".weight": torch.randn(shape, generator=rng) / 3 for k, shape in shapes.items()}
    shards = weights.copy()
    table = shards.pop(TABLE + "weight")
    for i, shard in enumerate(table.tensor_split(12)):
        shards[TABLE + f"shard_{i}.weight"] = shard.clone()
    save_file(shards, tmp_path / "model.safetensors")
    x = torch.randn(2, 13, 24, generator=rng)
    ids = torch.randint(4, 128, (2, 13), generator=rng)
    ids[0, [2, 6]] = ids[1, 8] = 3
    return Weights(tmp_path, "cpu", torch.float32), weights, x, ids


@pytest.mark.parametrize("mode", ["cpu", "tp"])
def test_ple_incremental_slot_reuse(checkpoint, mode, monkeypatch):
    w, _, x, ids = checkpoint
    monkeypatch.setenv("QWEN_PLE_DEVICE", mode)
    ple = PLE(w, "ple.", 1, slots=3)
    slots = torch.tensor([2, 0])
    full = ple(x, ids, slots, [0, 0])
    # Begin with one token. Switch batch order at both EOS and non-EOS boundaries.
    chunks = []
    for i, (start, stop) in enumerate([(0, 1), (1, 3), (3, 8), (8, 12), (12, 13)]):
        order = [i % 2, 1 - (i % 2)]
        segment = ple(x[order, start:stop], ids[order, start:stop], slots[order], [start, start])
        chunks.append(segment[order])
    torch.testing.assert_close(torch.cat(chunks, 1), full)
    reused = ple(x[:1], ids[:1], slots[1:], [0])
    torch.testing.assert_close(reused, full[:1])
    mixed, gate = Hyper(w, "hyper.")(x)
    torch.testing.assert_close(Hyper(w, "hyper.", combine=False)(x), mixed)
    assert gate.shape == (2, 13, 3)
    assert (gate > 0).all() and (gate < 2).all()


def test_ple_tp_sum_matches_all_mapped_rows(checkpoint, monkeypatch):
    w, weights, *_ = checkpoint
    indices = torch.arange(160).view(1, 40, 4)
    expected = weights[TABLE + "weight"].view(1, 40, 8)
    monkeypatch.setenv("QWEN_PLE_DEVICE", "cpu")
    torch.testing.assert_close(_Table(w, TABLE, 2, 152)(indices), expected)
    monkeypatch.setenv("QWEN_PLE_DEVICE", "tp")
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda x: None)
    contributions = []
    w.tp = 3
    for rank in range(w.tp):
        w.rank = rank
        contributions.append(_Table(w, TABLE, 2, 152)(indices))
    torch.testing.assert_close(sum(contributions), expected)


def test_ple_and_hyper_against_transformers(checkpoint):
    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    w, weights, x, ids = checkpoint
    reference = hf.Qwen4MoeTextPLELayer(w.cfg, 1, 1)
    hyper = hf.Qwen4MoeTextGatedResidual(w.cfg)
    for module, prefix in ((reference, "ple."), (hyper, "hyper.")):
        params = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
        missing, extra = module.load_state_dict(params, strict=False)
        assert not extra and not any(k.endswith(".weight") for k in missing)
    with torch.no_grad():
        expected = reference(x, ids, cache=None)
        mixed, _, injection = hyper(x)
    actual = PLE(w, "ple.", 1, slots=2)(x, ids, torch.arange(2), [0, 0])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(Hyper(w, "hyper.")(x), (mixed, injection))

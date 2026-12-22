"""Draft-only vocabulary, reductions and reusing the target's position metadata."""

import json
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

from qwen_engine.model import Model
from qwen_engine.p2p import DecodeRings
from qwen_engine.weights import Weights
from tests.ascend_parity import forced_top1, verify_path
from tests.tiny import tiny


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("int8", [False, True])
def test_prefix_tp_shards(tmp_path, monkeypatch, tied, int8):
    path = tiny(tmp_path, quant=True, mtp=True)
    config = json.loads((path / "config.json").read_bytes())
    config["text_config"]["tie_word_embeddings"] = tied
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("QWEN_MTP_INT8", str(int(int8)))
    monkeypatch.setenv("QWEN_MTP_VOCAB", "48")
    model = Model(path, draft=5)
    name = "embed_tokens" if tied else "lm_head"
    source = Weights(path, "cpu", torch.float32)
    full = source.project((name, 0))
    ref = full.proposal_head()
    assert torch.equal(model.head.weight, full.weight)
    assert torch.equal(model.draft_head.weight, ref.weight[:48])
    if int8:
        assert torch.equal(model.draft_head.scale, ref.scale[:48])
    shards = [
        Weights(path, "cpu", torch.float32, rank=i, tp=2).proposal_prefix(name, 48)
        for i in range(2)
    ]
    h = torch.randn(4, 5, 16, generator=torch.Generator().manual_seed(54))
    assert torch.equal(torch.cat([p.weight for p in shards]), ref.weight[:48])
    torch.testing.assert_close(torch.cat([p(h) for p in shards], -1), ref(h)[..., :48])
    # The proposal's rank stride is 24. The target's is still 64.
    model.tp = 2
    model.draft_head = shards[0]
    model.head = Weights(path, "cpu", torch.float32, rank=0, tp=2).project((name, 0))

    def gather(out, local):
        out[: len(local)].copy_(local)
        out[len(local) :, 0] = local[:, 0] + 10
        out[len(local) :, 1] = 3

    with patch("qwen_engine.model.dist.all_gather_into_tensor", gather):
        assert (model.top1(h, proposal=True) == 27).all()
        assert (model.top1(h) == 67).all()


def test_options(tmp_path, monkeypatch):
    path = tiny(tmp_path, mtp=True)
    w = Weights(path, "cpu", torch.float32, rank=0, tp=2)
    for count in (-4, 0, 33, 130):
        with pytest.raises(ValueError, match="QWEN_MTP_VOCAB"):
            w.proposal_prefix("lm_head", count)
    monkeypatch.setenv("QWEN_MTP_P2P", "1")
    with pytest.raises(ValueError, match="QWEN_MTP_P2P"):
        Model(path, draft=5)
    assert Model(path).draft_head is None


@pytest.mark.parametrize("packed", [False, True])
def test_fused_drafting_only_touches_final_mlp_row(tmp_path, monkeypatch, packed):
    path = tiny(tmp_path, mtp=True, quant=True)
    monkeypatch.setenv("QWEN_MTP_INT8", "1")
    monkeypatch.setenv("QWEN_MTP_VOCAB", "8")
    model = Model(path, slots=2, max_length=128, draft=5, mtp_prefill_kv=packed)
    inputs = (torch.arange(18).reshape(2, 9) * 7 + 2) % 128
    sizes = [7, 11] if packed else None
    if packed:
        inputs = inputs.flatten()[None]
    expected = verify_path(model, inputs, 5, {}, sizes)
    widths = []

    def reduce(delta, residual, gamma, ipc, gen, eps, offset):
        widths.append(delta.size(0))
        r = delta + residual
        return F.rms_norm(r, (r.size(-1),), gamma, eps), r

    rings = DecodeRings.__new__(DecodeRings)
    rings.ops = MagicMock()
    rings.ops.p2p_ar_rmsnorm.side_effect = reduce
    rings.ipc = rings.gen = None
    # Keep the CPU target unfused so the mock counts only proposal reductions.
    rings.forward = lambda m, x, b: target(x, b)

    def target(x, b):
        for layer in model.layers:
            x = layer(x, b)
        return model.norm(x)

    model.p2p, model.mtp_p2p = rings, True
    output, trace = verify_path(model, inputs, 5, {}, sizes)
    assert (output, trace) == expected
    # A long ordinary prefill only fuses rollout positions 2..5.
    prefill = 5 if packed else 4
    assert widths == [2, 2] * prefill + ([12, 2] + [2, 2] * 4) * 5
    mismatches, _ = forced_top1(model, inputs, output, sizes)
    assert mismatches == [[], []]
    assert any(value >= 8 for row in output for value in row)
    for draft, _ in trace:
        assert all(token < 8 for row in draft for token in row[1:])

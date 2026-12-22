"""Draft-only W8A8 must preserve the original target projection and greedy verification."""

import json

import pytest
import torch

from qwen_engine.model import Model, Runner
from qwen_engine.weights import Projection, Weights
from tests.tiny import tiny


def test_draft_channel_scales_and_chunk_boundary(monkeypatch):
    monkeypatch.setenv("QWEN_MTP_INT8", "1")
    w = torch.arange(4098 * 8, dtype=torch.float32).reshape(-1, 8) - 17
    w[4095].zero_()
    original = w.clone()
    head = Projection(w).proposal_head()
    scale = original.abs().amax(-1) / 127
    scale[4095] = 1
    torch.testing.assert_close(head.scale, scale)
    torch.testing.assert_close(head.weight, (original / scale[:, None]).round().to(torch.int8))
    assert torch.equal(w, original)
    assert head.proposal_head() is head  # Already W8A8.


def test_draft_rank_partition(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_MTP_INT8", "1")
    path = tiny(tmp_path, mtp=True)

    def shard(rank, tp):
        w = Weights(path, "cpu", torch.float32, rank, tp)
        return w.project(("lm_head", 0)).proposal_head()

    full = shard(0, 1)
    ranks = [shard(i, 2) for i in range(2)]
    h = torch.randn(8, 1, 16, generator=torch.Generator().manual_seed(331))
    local = torch.cat([head(h) for head in ranks], dim=-1)
    torch.testing.assert_close(local, full(h), atol=0, rtol=0)


@pytest.mark.parametrize("tied", [False, True])
def test_target_unchanged_by_quantized_drafting(tmp_path, monkeypatch, tied):
    path = tiny(tmp_path, mtp=True, quant=True)
    if tied:
        cfg = json.loads((path / "config.json").read_bytes())
        cfg["text_config"]["tie_word_embeddings"] = True
        (path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.delenv("QWEN_MTP_INT8", raising=False)
    full = Model(path, max_length=64, slots=2, draft=5)
    assert full.draft_head is full.head
    monkeypatch.setenv("QWEN_MTP_INT8", "1")
    model = Model(path, max_length=64, slots=2, draft=5)
    plain = Model(path, max_length=64, slots=2)
    assert plain.draft_head is None
    assert model.draft_head.weight.dtype == torch.int8
    assert model.head.weight.dtype == torch.float32 and model.head.scale is None
    h = torch.randn(2, 6, 16, generator=torch.Generator().manual_seed(53))
    assert torch.equal(model.head(h), full.head(h))
    assert torch.equal(model.top1(h), full.top1(h))
    assert torch.equal(model.top1(h, proposal=True), model.draft_head(h).argmax(-1))

    def generate(m):
        runner = Runner(m)
        rows = [1, 0]
        prompt = torch.tensor([[4, 5, 6], [7, 9, 11]])
        output = runner.prefill(rows, prompt, [0, 0])
        first = runner.pending[:, 1:].clone()
        while min(map(len, output)) < 20:
            for seq, chunk in zip(output, runner.decode(rows), strict=True):
                seq.extend(chunk)
        return [seq[:20] for seq in output], first

    expected, _ = generate(plain)
    assert generate(model)[0] == generate(full)[0] == expected
    # Deliberately ruin every proposal. The target must still choose each token.
    model.draft_head.weight.zero_()
    tokens, proposals = generate(model)
    assert not proposals.any() and tokens == expected
    assert torch.equal(model.head(h), full.head(h)) and torch.equal(model.embed, full.embed)

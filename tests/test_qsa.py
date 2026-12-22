"""Validate Qwen4 compressed key selection, causal masking and GQA."""

from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from qwen_engine.qsa import QSA


def _case(capacity=47, ratio=3, budget=9):
    generator = torch.Generator().manual_seed(124)
    cfg = SimpleNamespace(
        hidden_size=12,
        indexer_n_heads=8,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=budget,
        indexer_compress_ratio=ratio,
        rms_norm_eps=1e-6,
    )

    def rand(*shape):
        return torch.randn(shape, generator=generator)

    angles = (torch.arange(capacity)[:, None] * torch.tensor([1, 0.01])).repeat(1, 2)
    data = {
        "index_qk_proj.weight": rand(72, 12),
        "q_layernorm.weight": rand(8),
        "k_layernorm.weight": rand(8),
    }
    w = SimpleNamespace(
        cfg=cfg,
        device="cpu",
        dtype=torch.float32,
        tensor=data.__getitem__,
        project=lambda spec: lambda x: F.linear(x, data[spec[0] + ".weight"]),
    )
    args = w, "", 3, capacity, angles.cos(), angles.sin()
    x, q = rand(3, capacity, 12), rand(3, capacity, 4, 6)
    k, v = rand(3, capacity, 2, 6), rand(3, capacity, 2, 6)
    return args, (x, q, k, v), data


def _masked(q, k, v, mask):
    def repeat(x):
        return x.transpose(1, 2).repeat_interleave(q.size(2) // x.size(2), dim=1)

    y = F.scaled_dot_product_attention(q.transpose(1, 2), repeat(k), repeat(v), mask[:, None])
    return y.transpose(1, 2)


@pytest.mark.parametrize("ratio,budget", [(1, 4), (3, 9), (4, 128)])
def test_sparse_matches_transformers(ratio, budget):
    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    args, inputs, data = _case(ratio=ratio, budget=budget)
    w, _, batch, length, cos, sin = args
    x, q, k, v = inputs
    indexer = hf.Qwen4MoeTextQSAIndexer(w.cfg, 0)
    indexer.load_state_dict(data)
    counts = torch.arange(length + 1).repeat(batch, 1)
    ids = indexer(x, (cos[None], sin[None]), counts)
    mask = torch.zeros((batch, length, length + 1), dtype=torch.bool)
    mask.scatter_(2, (ids + 1).long(), True)
    expected = _masked(q, k, v, mask[:, :, 1:])
    y = QSA(*args)(*inputs, list(range(batch)), [0] * batch)
    torch.testing.assert_close(y, expected)


def test_causal_tail_and_earliest_ties():
    args, (x, q, k, v), data = _case(capacity=16, ratio=4, budget=8)
    data["index_qk_proj.weight"].zero_()
    index = QSA(*args)
    # All complete groups have tied scores. The current incomplete group
    # remains visible regardless of the indexer's completed-token budget.
    mask = torch.zeros(3, 16, 16, dtype=torch.bool)
    for pos in range(1, 17):
        mask[:, pos - 1, : min(8, pos)] = True
        mask[:, pos - 1, pos // 4 * 4 : pos] = True
    y = index(x, q, k, v, [0, 1, 2], [0, 0, 0])
    torch.testing.assert_close(y, _masked(q, k, v, mask))


def test_chunked_prefill_ragged_decode_and_reused_slot():
    args, (x, q, k, v), _ = _case(capacity=261)
    reference = QSA(*args)(x, q, k, v, [0, 1, 2], [0] * 3)
    index = QSA(*args)
    for row, cuts in [(2, [0, 1, 5, 16, 31, 260]), (0, [0, 2, 4, 133])]:
        for start, end in pairwise(cuts):
            y = index(x[[row], start:end], q[[row], start:end], k, v, [row], [start])
            torch.testing.assert_close(y, reference[[row], start:end])
    y = index(
        x[[2, 0], [260, 133]][:, None], q[[2, 0], [260, 133]][:, None], k, v, [2, 0], [260, 133]
    )
    torch.testing.assert_close(y[:, 0], reference[[2, 0], [260, 133]])
    k[2], v[2] = k[1], v[1]
    y = index(x[[1]], q[[1]], k, v, [2], [0])
    torch.testing.assert_close(y, reference[[1]])


def test_bounded_query_tiles():
    args, inputs, _ = _case(capacity=1031)
    index = QSA(*args)
    with patch.object(index, "_select", wraps=index._select) as select:
        result = index(*inputs, [0, 1, 2], [0, 0, 0])
        assert torch.isfinite(result).all()
        assert max(c.args[0].size(0) for c in select.call_args_list) <= 128
        assert sum(c.args[0].size(0) for c in select.call_args_list) == 3 * (1031 - 11)


def test_validates_geometry():
    args, inputs, _ = _case()
    with pytest.raises(ValueError, match="cache row"):
        QSA(*args)(*inputs, [0, 1, 2], [1, 0, 0])
    args[0].cfg.indexer_budget = 5
    with pytest.raises(ValueError, match="token budget"):
        QSA(*args)

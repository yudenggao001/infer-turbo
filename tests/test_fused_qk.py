from types import SimpleNamespace

import pytest
import torch

from qwen_engine.fused_qk import FusedQK, rope_cache


def test_partial_rope_storage():
    x = torch.randn(50, 32)
    layout = SimpleNamespace(cos=x.cos().repeat(1, 2), sin=x.sin().repeat(1, 2))
    cache = rope_cache(layout)
    assert cache is rope_cache(layout)
    torch.testing.assert_close(cache, torch.cat([x.cos(), x.sin()], 1))


@pytest.mark.parametrize("batch,width", [(1, 1), (4, 8), (1, 47)])
def test_interleaved_qkv_and_positions(batch, width):
    qkv = torch.arange(batch * width * 3584).view(batch, width, 3584)
    pos = torch.arange(3, 3 + batch * width).view(batch, width)
    fn = FusedQK.__new__(FusedQK)
    fn.q, fn.k, fn.cache, fn.eps = object(), object(), object(), 1e-6

    def call(rows, q, k, cache, positions, eps, nq, nkv):
        assert q is fn.q and k is fn.k and cache is fn.cache
        assert (eps, nq, nkv) == (1e-6, 6, 1)
        assert torch.equal(positions, pos.flatten())
        query, key, value = rows.split([3072, 256, 256], dim=1)
        query, gate = query.unflatten(-1, (6, 512)).chunk(2, dim=-1)
        return query, key, value, gate

    fn.op = call
    query, key, value, gate = fn(qkv, pos)
    assert key.shape == value.shape == (batch, width, 1, 256)
    assert query.shape == gate.shape == (batch, width, 6, 256)
    assert torch.equal(
        torch.cat([torch.cat([query, gate], -1).flatten(2), key.flatten(2), value.flatten(2)], -1),
        qkv,
    )

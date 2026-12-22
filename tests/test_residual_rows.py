from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from qwen_engine.attention import Batch
from qwen_engine.model import Model
from tests.test_p2p import _fused, _rings
from tests.tiny import tiny


@pytest.mark.parametrize("rank", range(4))
def test_residual_stays_local(tmp_path, rank):
    m = Model(tiny(tmp_path), dtype=torch.bfloat16, slots=4, max_length=96)
    ops = MagicMock()
    ops.p2p_ar_rmsnorm.side_effect = _fused
    ring = _rings(ops)
    x = torch.randn(4, 8, 16, generator=torch.Generator().manual_seed(718)).bfloat16()
    rows = list(range(4))
    b = Batch(m.layout, torch.ones(4, 8, dtype=torch.long), rows, [0] * 4)
    expected = ring.forward(m, x, b)
    calls = []

    def local(all_rows):
        return all_rows.chunk(4)[rank]

    def fused(delta, residual, gamma, eps):
        previous = ops.p2p_ar_rmsnorm.call_args_list[len(calls)].args
        assert torch.equal(delta, previous[0])
        assert torch.equal(residual, local(previous[1]))
        assert gamma is previous[2] and eps == previous[5]
        calls.append(gamma)
        h, r = _fused(*previous)
        return h, local(r)

    m.residual_rows = {32}
    m.residual_ring = SimpleNamespace(local=local, call=fused)
    result = ring.forward(m, x, b)
    assert len(calls) == 2 * len(m.layers)
    assert torch.equal(result, expected)
    # Prompt projection and unsupported verification widths stay on the
    # full residual. The next batch always starts from a full embedding.
    b.prefill = True
    ring.forward(m, x, b)
    b.prefill = False
    m.residual_rows = {64}
    assert torch.equal(ring.forward(m, x, b), expected)
    assert len(calls) == 2 * len(m.layers)


@pytest.mark.parametrize("bad", ["none", "hidden", "residual"])
def test_launch_check(monkeypatch, bad):
    ops = MagicMock()
    ops.p2p_ar_rmsnorm.side_effect = _fused
    rings = _rings(ops)
    norm = SimpleNamespace(weight=torch.ones(5120, dtype=torch.bfloat16), eps=1e-6)
    monkeypatch.setattr("qwen_engine.p2p.dist.all_reduce", lambda tensor: None)
    calls = []

    def local(r):
        return r.chunk(4)[2]

    def invoke(delta, residual, gamma, eps):
        expected = ops.p2p_ar_rmsnorm.call_args.args
        calls.append(delta.size(0))
        assert torch.equal(expected[0], delta)
        h, r = _fused(*expected)
        if bad == "hidden":
            h[0, 0] += 1
        if bad == "residual":
            local(r)[0, 0] += 1
        return h, local(r)

    kernel = SimpleNamespace(rank=2, local=local, call=invoke)
    if bad == "none":
        rings.check_shards(kernel, norm, {16, 8})
    else:
        with pytest.raises(RuntimeError, match="disagrees"):
            rings.check_shards(kernel, norm, {16, 8})
    assert calls == [8, 8, 16, 16]

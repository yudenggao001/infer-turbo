"""Prefill-only GDN split projections and initial cache semantics."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from qwen_engine.attention import Batch
from qwen_engine.gdn import _mega
from qwen_engine.model import Model, Runner
from qwen_engine.overlap import _Half
from qwen_engine.weights import Projection
from tests.test_gdn import _case
from tests.test_prefill_quant import _from_quant, _quant
from tests.tiny import tiny


def test_invalid_backend_and_projection(tmp_path, monkeypatch):
    path = tiny(tmp_path)
    monkeypatch.setenv("QWEN_GDN_FRESH", "1")
    with pytest.raises(ValueError, match="infer_ops"):
        Model(path)
    monkeypatch.setenv("QWEN_GDN_SPLIT", "1")
    with pytest.raises(ValueError, match="W8A8"):
        Model(path, gdn_backend="infer_ops")


def test_page_zero_and_mixed_packed_starts(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_GDN_FRESH", "1")
    m = Model(tiny(tmp_path, mtp=True), slots=3, draft=5, gdn_backend="infer_ops")
    ids = torch.arange(32).view(1, -1)
    b = Batch(m.layout, ids, [2, 0, 1], [0, 19, 0], prefill=True, lengths=[7, 8, 17])
    assert b.gdn_reads.tolist() == [-1, 0, -1]
    assert b.pages.tolist() == [12, 0, 6]
    fresh = Batch(m.layout, ids, [0], [0], prefill=True)
    assert fresh.pages.tolist() == [0] and fresh.gdn_reads.tolist() == [-1]
    for other in (
        Batch(m.layout, ids, [0], [1], prefill=True),
        Batch(m.layout, ids[:, :1], [0], [0], prefill=True),
        Batch(m.layout, ids, [0], [0]),
    ):
        assert other.gdn_reads is None


def test_prefill_kernel_separate_reads_and_writes():
    inputs, weights, cache = _case(nk=1, nv=2, dk=128, dv=128, dtype=torch.bfloat16)
    slots = torch.tensor([2, 0], dtype=torch.int32)
    reads = torch.tensor([2, -1], dtype=torch.int32)
    ops = MagicMock()
    with patch.object(torch, "npu", create=True) as npu:
        npu.current_stream.return_value.npu_stream = 0
        _mega(ops, *inputs, *weights, *cache, slots, None, read_pages=reads)
    args, kwargs = ops.mega_gdn_paged_prefill.call_args
    assert args[8].tolist() == [2, -1]
    assert args[9].tolist() == [2, 0]
    assert kwargs["global_null"] is False


@pytest.mark.parametrize("fused", [False, True])
def test_compact_inputs_and_fresh_outputs(tmp_path, monkeypatch, fused):
    path = tiny(tmp_path, quant=True, mtp=True)
    model = Model(path, slots=2, max_length=1024, draft=3)
    monkeypatch.setenv("QWEN_GDN_SPLIT", "1")
    test = Model(path, slots=2, max_length=1024, draft=3)
    attn = test.layers[0].attn
    ids = torch.arange(514).view(2, 257) % 123 + 3
    b = Batch(test.layout, ids, [1, 0], [0, 0], prefill=True)
    assert attn.input_projection(b) is attn.split_proj
    assert attn.input_projection(Batch(test.layout, ids, [1, 0], [0, 0])) is attn.proj
    x = test.embed[ids]
    expected = attn.proj(x)
    with patch.object(Projection, "from_quant", _from_quant):
        if fused:
            half = _Half(x, b, False)
            half.delta = torch.zeros_like(x)
            pair, hidden = half.quantized(test.layers[0].pre, attn.split_proj, _quant)
            expected = attn.proj(hidden)
            ops = SimpleNamespace(gamma_add_rmsnorm_quant_dual=_quant)
            half.delta = torch.zeros_like(x)
            output = half.attention(test.layers[0], ops)
            ref = model.layers[0].attn(hidden, b)
            torch.testing.assert_close(output, ref, atol=0, rtol=0)
        else:
            pair = attn.split_proj(x)
        assert all(t.is_contiguous() for t in pair)
        torch.testing.assert_close(torch.cat(pair, -1), expected, atol=0, rtol=0)

    def run(m):
        runner = Runner(m)
        return [runner.prefill(b.rows, ids, b.starts), runner.decode(b.rows), runner.decode(b.rows)]

    assert run(test) == run(model)

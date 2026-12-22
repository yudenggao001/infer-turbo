"""CPU checks of the long-prompt add + RMSNorm + quantization path."""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from qwen_engine.attention import Batch
from qwen_engine.model import Model, Runner
from qwen_engine.weights import Projection
from tests.tiny import tiny


@pytest.mark.parametrize("mode", ["invalid", "mlp", "1"])
def test_refuse_unsupported_prefill(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("QWEN_PREFILL_QUANT", mode)
    with pytest.raises(ValueError, match="QWEN_PREFILL_QUANT"):
        Model(tiny(tmp_path))


def _quant(x, residual, gamma, eps, offset):
    assert x.ndim == residual.ndim == 2 and offset == 0.0
    r = residual + x
    h = F.rms_norm(r, (r.size(-1),), gamma, eps)
    step = h.abs().amax(-1) / 127
    step = torch.where(step == 0, 1.0, step)
    q = (h / step[:, None]).round().clamp(-127, 127).to(torch.int8)
    return q, step, r, h


def _from_quant(self, q, step, dtype):
    assert q.ndim == 2 and q.dtype == torch.int8 and step.shape == (len(q),)
    acc = q.int() @ self.weight.t().int()
    return (acc.float() * step[:, None] * self.scale).to(dtype)


@pytest.mark.parametrize("mode", ["mlp", "1"])
@pytest.mark.parametrize("packed", [False, True])
def test_quant_prefill_attention_and_mlp(tmp_path, monkeypatch, mode, packed):
    monkeypatch.delenv("QWEN_PREFILL_QUANT", raising=False)
    model = Model(tiny(tmp_path, quant=True, mtp=True), slots=3, draft=3, mtp_prefill_kv=True)
    # Exercise both attention types after the initial layer.
    model.layers.append(copy.deepcopy(model.layers[0]))
    assert model.prefill_quant == "0"
    model.overlap_threshold = 1
    ids = (torch.arange(57) % 123 + 3).reshape(3, 19)
    lengths = None
    if packed:
        ids = ids.reshape(1, -1)
        lengths = [14, 23, 20]
    rows = [1, 2, 0]
    starts = [0, 0, 0]
    calls = []

    def quant(*args):
        calls.append("single")
        return _quant(*args)[:3]

    def dual(*args):
        calls.append("dual")
        return _quant(*args)

    def reduce(x, *, async_op):
        assert async_op
        return SimpleNamespace(wait=lambda: x.mul_(2))

    def run():
        runner = Runner(model)
        b = Batch(model.layout, ids, rows, starts, prefill=True, lengths=lengths)
        hidden = model.forward(b)
        output = runner.prefill(rows, ids, starts, lengths=lengths)
        output.extend(runner.decode(rows))
        return hidden, output, runner.pending

    monkeypatch.setattr(dist, "all_reduce", reduce)
    expected = run()
    model.prefill_quant = mode
    model.prefill_ops = SimpleNamespace(
        gamma_add_rmsnorm_quant=quant, gamma_add_rmsnorm_quant_dual=dual
    )
    monkeypatch.setattr(Projection, "from_quant", _from_quant)
    actual = run()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    # Two prefills per run, two halves per layer, no fusion on decode or MTP.
    assert calls.count("single") == (16 if mode == "1" else 12)
    assert calls.count("dual") == (4 if mode == "1" else 0)

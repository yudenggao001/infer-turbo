import os
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from qwen_engine import gate34
from qwen_engine.rs_prefill import _gate_rows, _Half
from tests.gate34_ab import Audit, configure, options


@pytest.fixture
def loader():
    gate34.load_pair.cache_clear()
    yield
    gate34.load_pair.cache_clear()


@pytest.mark.parametrize("initial", ["none", "base", "new", "pair"])
def test_loading(monkeypatch, loader, initial):
    ops = [NS(default="base"), NS(default="overlap")]
    registry = [
        ops[0] if initial in ("pair", "base") else None,
        ops[1] if initial in ("pair", "new") else None,
    ]
    seen = []

    def load(path):
        seen.append(path)
        registry[:] = ops

    monkeypatch.setattr(gate34, "registered", lambda: registry)
    monkeypatch.setattr(gate34, "find_spec", lambda name: NS(origin="combo.so"))
    monkeypatch.setattr(torch.ops, "load_library", load)
    if initial in ("new", "base"):
        with pytest.raises(RuntimeError, match="fresh worker"):
            gate34.load_pair()
    else:
        for _ in range(2):
            assert gate34.load_pair() == ("base", "overlap")
    assert seen == (["combo.so"] if initial == "none" else [])


@pytest.mark.parametrize("tail", [False, True])
def test_retain_2048(monkeypatch, tail):
    monkeypatch.setenv("QWEN_GATE16_2048", "19" if tail else "0")
    monkeypatch.setattr(gate34, "load_pair", lambda: (lambda *a: 16, "candidate"))
    monkeypatch.setitem(
        sys.modules,
        "tail20",
        NS(selected=lambda _: 19, prepare=lambda: None, gate=lambda *a: a[-1]),
    )
    op = gate34.Combined()
    p = NS(weight=NS(shape=(68, 160, 128, 32)), packed_mm=True)
    assert op.eligible(2048, p) == tail
    if tail:
        assert op.run(torch.empty(2048), None, None, None, 0) == 19
    assert op.eligible(2560, p)
    assert not op.eligible(2561, p)
    assert op.run(torch.empty(2560), None, None, None, 0) == 16


class Down:
    def from_quant(self, q, s, dtype):
        assert dtype == torch.bfloat16 and s.ndim == 1
        return (q.float() * s[:, None]).bfloat16()

    def __call__(self, y):
        return y


@pytest.mark.parametrize("rows", [2048, 2433, 2559, 2560, 4935, 5120, 6033, 10240, 10241])
@pytest.mark.parametrize("active", [True, False])
def test_real_rows(monkeypatch, rows, active):
    padded = _gate_rows(rows)
    aligned = (rows + 3) // 4 * 4
    q = torch.arange(padded).remainder(100).to(torch.int8).unsqueeze(1)
    step = torch.ones(padded)
    expected = q[:aligned].bfloat16()
    expected[rows:].copy_(expected[rows - 1 : rows])
    seen = []

    def gate(q, w, scale, token, formula):
        assert formula == 0
        return q.bfloat16()

    def candidate(q, w, scale, token, separate):
        assert not separate
        seen.append(len(q))
        return q.bfloat16(), q, token

    model = NS(
        rs_gate16=(NS(eligible=lambda *a: True, run=gate), 0),
        rs_gate_pad=True,
        rs_gate34=candidate if active else None,
    )
    h = NS(
        take=lambda: (q[:rows], step[:rows]),
        model=model,
        initial=torch.empty(aligned, 1),
        down_pad=aligned != rows,
        pending=(q, step),
    )
    layer = NS(mlp=NS(gate_up=NS(weight=None, scale=None), out=Down()))
    actual = _Half.mlp(h, layer)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert seen == ([padded] if active and 2560 <= padded <= 10240 else [])


def test_config_check(monkeypatch):
    m = NS(tp=4, cfg=NS(q4=False, num_experts=0), prefill_quant="1", layers=[])
    monkeypatch.setenv("QWEN_GATE16", "div")
    monkeypatch.setenv("QWEN_RS_PREFILL", "1")
    monkeypatch.setenv("QWEN_RS_MLP", "0")
    monkeypatch.setattr(gate34, "Combined", lambda: NS(candidate="new"))
    gate34.prepare(m, "1")
    assert m.rs_gate34 == "new"
    for k, v in (("QWEN_GATE16", "product"), ("QWEN_RS_PREFILL", "serial"), ("QWEN_RS_MLP", "1")):
        with monkeypatch.context() as cx:
            cx.setenv(k, v)
            with pytest.raises(ValueError):
                gate34.prepare(m, "1")


def test_fair_and_control(monkeypatch):
    for k in (
        "DECODE_BURST",
        "DECODE_FIRST_ROUNDS",
        "PREFILL_REFILL",
        "PREFILL_PAIR",
        "COALESCE_ORDER",
        "REFILL_ORDER",
        "BURST_MAX_TOKENS",
    ):
        monkeypatch.setenv("QWEN_" + k, "")
    m, layer = NS(), NS()
    configure(m, [(layer, "qk")], "fair")
    assert os.environ["QWEN_REFILL_ORDER"] == os.environ["QWEN_COALESCE_ORDER"] == "tier"
    assert os.environ["QWEN_BURST_MAX_TOKENS"] == "64"
    assert os.environ["QWEN_DECODE_BURST"] == "1"
    assert os.environ["QWEN_DECODE_FIRST_ROUNDS"] == "2"
    assert os.environ["QWEN_PREFILL_PAIR"] == "0"
    assert layer.prefill_qk == "qk"
    configure(m, [(layer, "qk")], "control")
    assert os.environ["QWEN_REFILL_ORDER"] == "fifo"
    assert layer.prefill_qk is None
    args = options(
        ["--ordered", "--model", "m", "--inputs", "i", "--flows", "f", "--modes", "fair"]
    )
    assert args.gates == ["0", "1", "0"]


def test_audit_detects_bad_code(monkeypatch):
    def quant(y, **kwargs):
        return y.to(torch.int8), torch.ones(y.size(0))

    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu_dynamic_quant=quant))
    audit = Audit(lambda q, *a: q.bfloat16(), 1)
    q = torch.ones(8, 4, dtype=torch.int8)
    bad = lambda *a: (q.bfloat16(), q + 1, torch.ones(8))
    audit(bad, q, torch.ones(8), NS(weight=None, scale=None), Down(), 7, 8)
    assert audit.failed == {"codes", "down_bf16"}

"""CPU-only RS Down dispatch, tail and comparison harness checks."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from qwen_engine import rs_prefill as rs
from tests import rs_mlp_ab as ab


def test_prepare(monkeypatch):
    model = NS(layers=[], rs_prefill="1", tp=4, prefill_quant="1", overlap_serial=False)
    monkeypatch.setattr(torch, "npu", NS(Stream=object), raising=False)
    for var in (
        "QWEN_GATE16",
        "QWEN_RS_MLP",
        "QWEN_RS_PARALLEL",
        "QWEN_RS_GATE_PAD",
        "QWEN_RS_DOWN_PAD",
    ):
        monkeypatch.delenv(var, raising=False)
    backend = Mock()
    monkeypatch.setattr(rs, "_load_mlp", backend)
    rs.prepare(model)
    assert model.rs_mlp is None
    backend.assert_not_called()
    monkeypatch.setenv("QWEN_RS_MLP", "ring")
    with pytest.raises(ValueError, match="QWEN_RS_MLP"):
        rs.prepare(model)
    monkeypatch.setenv("QWEN_RS_MLP", "1")
    rs.prepare(model)
    assert model.rs_mlp is backend.return_value
    backend.assert_called_once_with()


def test_load(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", NS())
    monkeypatch.setattr(rs, "find_spec", lambda name: None)
    rs._load_mlp.cache_clear()
    with pytest.raises(RuntimeError, match="_mlp22_op"):
        rs._load_mlp()
    path = "/work/mlp22/_mlp22_op.abi.so"
    find = Mock(return_value=NS(origin=path))
    loader, op = Mock(), Mock()
    monkeypatch.setattr(rs, "find_spec", find)
    monkeypatch.setattr(torch, "ops", NS(load_library=loader, qwen_mlp22=NS(down=NS(default=op))))
    try:
        assert rs._load_mlp() is rs._load_mlp() is op
        find.assert_called_once_with("_mlp22_op")
        loader.assert_called_once_with(path)
    finally:
        rs._load_mlp.cache_clear()


def tensor(shape, dtype=torch.bfloat16):
    return NS(
        shape=shape,
        ndim=len(shape),
        size=lambda i: shape[i],
        device=NS(type="npu", index=0),
        is_contiguous=lambda: True,
        data_ptr=lambda: 32,
        fmt=2,
        dtype=dtype,
    )


@pytest.mark.parametrize("rows", [1279, 1280, 1281, 2048, 6912, 8192, 10239, 10240, 10241])
def test_eligible(rows, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", NS(get_npu_format=lambda t: t.fmt))
    x = tensor((rows, 4352))
    w = tensor((40, 136, 128, 32), torch.int8)
    scale = tensor((5120,))
    proj = Mock(packed_mm=object(), weight=w, scale=scale)
    ring = Mock(return_value=("y", "q", "step"))
    model = NS(rs_mlp=ring)
    if 1280 <= rows <= 10240:
        assert rs._down(model, proj, x) == "y"
        ring.assert_called_once_with(x, w, scale, False)
        proj.assert_not_called()
    else:
        assert rs._down(model, proj, x) is proj.return_value
        ring.assert_not_called()
    ring.reset_mock()
    for obj, attr, value in [
        (proj, "packed_mm", None),
        (proj, "scale", None),
        (w, "dtype", torch.uint8),
        (w, "shape", (5120, 4352)),
        (scale, "dtype", torch.float32),
        (scale, "shape", (5120, 1)),
        (x, "device", NS(type="cpu")),
        (x, "dtype", torch.float16),
        (x, "ndim", 3),
        (x, "size", lambda i: 2048),
        (w, "device", NS(type="npu", index=1)),
        (x, "is_contiguous", lambda: False),
        (w, "is_contiguous", lambda: False),
        (x, "data_ptr", lambda: 0),
        (w, "data_ptr", lambda: 2),
        (scale, "data_ptr", lambda: 33),
        (w, "fmt", 29),
    ]:
        with monkeypatch.context() as m:
            m.setattr(obj, attr, value)
            assert rs._down(model, proj, x) is proj.return_value
            ring.assert_not_called()


class Down:
    weight = object()
    scale = object()

    def __init__(self):
        self.ordinary, self.ring = [], []

    def __call__(self, x):
        self.ordinary.append(len(x))
        return x.square()

    def op(self, x, w, scale, full):
        assert (w, scale, full) == (self.weight, self.scale, False)
        self.ring.append(len(x))
        return x.square(), None, None


@pytest.mark.parametrize("n", [1279, 1280, 2048, 2433, 2558, 2559, 6912, 10239, 10241])
@pytest.mark.parametrize(
    "gate,pad,replica",
    [(False, False, False), (True, False, False), (True, True, False), (True, True, True)],
)
def test_half(n, gate, pad, replica, monkeypatch):
    align = n + (-n % 4)
    total = max(align, rs._gate_rows(n)) if pad else align
    rows = total if pad and rs._gate_rows(n) > n else n
    fused = gate and rows >= 2560 and not rows % 128
    direct = fused and replica and rows >= align
    used = align if direct else n
    down = Down()
    x = torch.zeros((1, n, 8), dtype=torch.bfloat16)
    hook = NS(eligible=lambda m, p: m >= 2560 and not m % 128, run=lambda q, *args: q.bfloat16())
    model = NS(
        tp=4,
        rank=3,
        rs_gate16=(hook, 0) if gate else None,
        rs_gate_pad=pad,
        rs_down_pad=replica,
        rs_mlp=down.op,
    )
    layer = NS(
        mlp=NS(out=down, gate_up=NS(weight=None, scale=None, from_quant=lambda q, *a: q.bfloat16()))
    )
    lane = rs._Half(model, x, NS(ids=torch.empty((1, n))), None, None)
    monkeypatch.setattr(rs, "swiglu", lambda t: t)
    monkeypatch.setattr(rs, "_eligible_down", lambda t, p: 1280 <= len(t) <= 10240)
    monkeypatch.setattr(lane, "_normalize", lambda *a: (lane.partial,))
    for i in range(2):
        q = ((torch.arange(total * 8) + i) % 83).to(torch.int8).view(total, 8)
        q[n:] = -127
        lane.pending = q, torch.ones(total)
        result = lane.mlp(layer)
        assert result.shape == (used, 8)
        lane.submit(result, None)
        expected = q[:n].bfloat16().square()
        assert torch.equal(lane.partial[n:], expected[-1:].expand(align - n, -1))
        assert torch.equal(lane.take()[0], expected)
    assert down.ring == ([used, used] if 1280 <= used <= 10240 else [])
    assert down.ordinary == ([] if down.ring else [used, used])


@pytest.mark.parametrize("error", ["none", "sign", "bypass", "tail"])
def test_audit(monkeypatch, error):
    monkeypatch.setattr(ab.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(rs, "_eligible_down", lambda t, p: error != "bypass")
    proj = Down()

    def op(*args):
        y, q, step = proj.op(*args)
        if error == "sign":
            y[0, 0] = -0.0
        return y, q, step

    model = NS(
        rs_mlp=op,
        layers=[NS(mlp=NS(out=proj))],
        rank=0,
        tp=4,
        device="cpu",
        norm=object(),
        rs_down_pad=True,
    )
    x = torch.zeros((4, 8), dtype=torch.bfloat16)
    lane = rs._Half(model, x[:3], NS(ids=torch.empty((1, 3))), None, None)
    monkeypatch.setattr(lane, "_normalize", lambda *a: (lane.partial,))

    def run():
        with ab.audit(model, True):
            y = rs._down(model, proj, x)
            if error == "tail":
                y[-1] = -1
            lane.submit(y, model.norm)
        assert model.rs_mlp is op

    if error == "none":
        run()
    else:
        with pytest.raises(AssertionError, match="invalid coverage or mismatch"):
            run()


def test_compare(monkeypatch):
    records = []
    down = Down()
    model = NS(
        rs_mlp=down.op,
        layers=[NS(mlp=NS(out=down))],
        rank=0,
        tp=4,
        device="cpu",
        norm=object(),
        layout=None,
    )
    monkeypatch.setattr(ab.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(ab.dist, "barrier", lambda: None)
    monkeypatch.setattr(
        torch, "npu", NS(synchronize=lambda: None, max_memory_allocated=lambda: 0), raising=False
    )
    monkeypatch.setattr(ab, "emit", lambda m, **kwargs: records.append(kwargs))
    monkeypatch.setattr(rs, "_eligible_down", lambda t, p: True)
    monkeypatch.setattr(
        ab,
        "Batch",
        lambda l, ids, rows, starts, **kwargs: NS(ids=ids, rows=rows, starts=starts, **kwargs),
    )
    model.top1 = lambda h: h.argmax(-1)

    def forward(b):
        x = b.ids.unsqueeze(-1).expand(-1, -1, 8).bfloat16()
        if not getattr(b, "prefill", False):
            assert b.rows == [1, 0] and b.starts == [3, 6] and b.ids.shape == (2, 1)
            return x
        assert b.lengths == [3, 6] and b.rows == [1, 0] and b.starts == [0, 0]
        lane = rs._Half(model, x, b, None, None)
        lane._normalize = lambda *a: (lane.partial,)
        lane.submit(rs._down(model, down, x.flatten(0, 1)), model.norm)
        return lane.take()[0].view_as(x)

    model.forward = forward
    ab.compare(model, "packed", [[1, 2, 3], [1, 2, 3, 4, 5, 6]], 1)
    assert model.rs_mlp == down.op
    assert len([r for r in records if r["phase"] == "audit"]) == 1
    assert set(records[-1]["median_ms"]) == {"base", "ring"}
    assert down.ring == [9] * 3

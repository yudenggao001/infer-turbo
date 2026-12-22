# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of the experiment harness and closed-over ring contract."""

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import bench
import generate_kernel
import p2p20
import pytest
import quant_probe
import select_mode
import torch


def test_encoding():
    assert len(p2p20.MODES) == len(set(p2p20.MODES.values())) == 108
    assert p2p20.MODES["div.div.fp32.safe"] == 0
    assert p2p20.MODES["mul.mul127.half.one"] == 105
    assert p2p20.MODES["rinv.invmax.half.raw"] == 182
    for v in p2p20.MODES.values():
        assert (v & 3) < 3 and (v >> 2 & 7) < 6 and 0 <= v < 192


def test_midpoints():
    x = quant_probe.stimulus()
    assert x.shape == (128, 5120) and x.dtype == torch.bfloat16
    z = x.float()
    s = z.abs().amax(-1, keepdim=True) / 127
    q = (z / s).round().to(torch.int8)
    summary = quant_probe.analyze(x, q, s)
    assert summary["int8_bad"]["div_div_fp32"] == 0
    assert summary["int8_bad"]["div_div_half"] > 0
    assert summary["int8_bad"]["inv_div_fp32"] > 0
    assert summary["scale_bad"]["div"] == 0 < summary["scale_bad"]["mul"]
    assert select_mode.count(torch.tensor([0.0]), torch.tensor([-0.0])) == 1


def test_eligibility():
    assert sum(bench.is_quant("mixed", i) for i in range(128)) == 80
    assert sum(bench.is_quant("pure", i) for i in range(128)) == 128
    opts = ["--mode", "div.div.fp32.safe"]
    for options in (
        ["--rows", "7"],
        ["--rows", "132"],
        ["--chain", "3"],
        ["--gate18", "--rows", "64"],
    ):
        with pytest.raises(SystemExit):
            bench.parse([*opts, *options])
    assert bench.parse(opts).rows == [8, 16, 24, 32, 64, 96, 128]


def test_generator():
    if "INFER_OPS" not in os.environ:
        pytest.skip("Set INFER_OPS for the local source checks")
    src = generate_kernel.generate(Path(os.environ["INFER_OPS"]))
    assert hashlib.sha256(src).hexdigest() == generate_kernel.TARGET
    assert b"resGm[localOff]" in src and b"resOutGm[localOff]" in src
    assert b"resGm[myRowOff]" not in src and b"resOutGm[peerRowOff]" not in src
    assert b"yScaleGm[peerRow]" in src and b"yOutI8Gm[peerRowOff]" in src
    assert src.count(b"tileSignal_.Publish(") == 2
    assert src.count(b"{") == src.count(b"}")
    assert (
        src.index(b"ComputeRmsNormRowInPlace(uValF")
        < src.rindex(b"Cast(uOutBf, uValF")
        < src.index(b"QuantizeRounded(")
    )
    assert b"gen2" not in src and b"slotDataOff2" not in src


def quant(h, dst_type=torch.int8):
    scale = h.float().abs().amax(-1) / 127
    q = (h.float() / scale.clamp_min(1e-38)[:, None]).round().to(dst_type)
    return q, scale


def test_filter(monkeypatch):
    def candidate(x, key):
        q, s = quant(x)
        if key == "bad":
            q[1, 0] += 1
        return q, s

    monkeypatch.setattr(p2p20, "probe", candidate)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_dynamic_quant=quant))
    matched, checks = select_mode.eval_modes("cpu", ["ok", "bad"], trace=False)
    assert matched == ["ok"] and checks["mantissa"] == {"bad": [1, 0]}


class Ring:
    def __init__(self):
        self.rings = SimpleNamespace(ipc=torch.zeros(1), gen=torch.zeros(384, dtype=torch.long))
        self.rank = 1

    def local(self, res):
        return res.chunk(4)[self.rank]

    def call(self, x, r, gamma, eps):
        self.rings.gen[: len(r) * 8 : 8] += 2
        return (x * gamma).bfloat16(), (self.local(x) + r).bfloat16()


class Bound:
    def __init__(self, inject_error):
        self.ring = Ring()
        self.inject_error = inject_error

    def call(self, x, r, gamma, eps, *, audit):
        h, state = self.ring.call(x, r, gamma, eps)
        q, s = quant(h)
        if self.inject_error == "scale":
            s[0] += 1.0
        if self.inject_error == "generation":
            self.ring.rings.gen[0] += 1
        if self.inject_error == "audit" and audit:
            h.fill_(1)
        return (q, s, state, self.ring.local(h)) if audit else (q, s, state)


@pytest.mark.parametrize("layout", ["pure", "mixed"])
@pytest.mark.parametrize("error", [None, "scale", "generation", "audit"])
def test_host_chain(monkeypatch, layout, error):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_dynamic_quant=quant))
    monkeypatch.setattr(bench.dist, "broadcast", lambda *a: None)
    monkeypatch.setattr(bench.dist, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(bench, "measure", lambda *a: {})
    args = bench.parse(["--mode", "div.div.fp32.safe", "--inputs", "2"])
    if error:
        with pytest.raises(RuntimeError if error == "generation" else AssertionError):
            bench.trial(args, Bound(error), 8, layout)
    else:
        bench.trial(args, Bound(error), 8, layout)


def test_adapter(monkeypatch):
    fake = SimpleNamespace(run=SimpleNamespace(default=lambda *args: args[-4:]))
    monkeypatch.setattr(p2p20, "load", lambda: fake)
    ring = Ring()
    ring.rings.ops = True
    ring.peers = (1, 2, 3)
    ring.address = ring.rings.ipc.data_ptr()
    q = p2p20.Bound(ring, "div.div.fp32.safe")
    assert len(q.call(None, None, None, 1e-6)) == 3
    assert q.call(None, None, None, 1e-6, audit=True) == (3, 1e-6, 0, True)
    ring.rings.ops = None
    with pytest.raises(RuntimeError, match="Closed"):
        q.call(None, None, None, 1e-6)

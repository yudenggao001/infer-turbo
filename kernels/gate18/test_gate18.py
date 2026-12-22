# SPDX-License-Identifier: Apache-2.0
"""CPU checks for all small-M splits, guards, arithmetic and benchmark plumbing."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import bench
import gate18
import generate_kernel
import pytest
import torch


def assignments(cores, m):
    half = (m + 1) // 2
    for bid in range(cores):
        n, rem = divmod(34, cores)
        base = 2 * (bid * n + min(bid, rem))
        count = 2 * (n + (bid < rem))
        for wave in range(0, count, 2):
            gate, up = [((base + wave + j) // 2 + j * 34) for j in (0, 1)]
            assert gate + 34 == up and 0 <= gate < 34
            for sub in (0, 1):
                start = sub * half
                nr = min(half, m - start)
                assert 0 <= nr <= 16 and nr * 128 // 64 <= 32
                for r in range(start, start + nr):
                    yield r, gate


@pytest.mark.parametrize("cores", gate18.CORES)
def test_schedule_and_rounding(cores):
    rng = torch.Generator().manual_seed(37)
    for m in range(1, 33):
        pairs = list(assignments(cores, m))
        assert len(pairs) == len(set(pairs)) == m * 34
        accum = torch.randint(-(2**25), 2**25, (m, 68), generator=rng)
        scale = torch.rand(68, generator=rng).bfloat16() * 0.001
        step = torch.rand(m, 1, generator=rng) * 0.0002
        rounded = (accum.float() * scale.float() * step).bfloat16().float()
        gate, up = rounded.chunk(2, -1)
        expected = ((gate / (1 + torch.exp(-gate))) * up).bfloat16()
        output = torch.empty_like(expected)
        rows, cols = torch.tensor(pairs).t()
        g, u = [
            (accum[rows, j].float() * scale[j].float() * step[rows, 0]).bfloat16().float()
            for j in (cols, cols + 34)
        ]
        output[rows, cols] = ((g / (1 + torch.exp(-g))) * u).bfloat16()
        assert bench.differences(expected, output) == 0


def test_workspace_and_l1():
    rows, bn = 16, 128
    bank = rows * bn * 10 + (bn + rows * 9) * 4 + bn * 2
    assert bank % 32 == 0 and 2 * bank <= 192 * 1024
    assert 17 * 3 * 32 * bn * 4 == 835584
    assert (512 * 1024 - 6 * bn * 512) // (32 * 512) == 8


@pytest.mark.parametrize("m", [0, 1, 3, 8, 16, 31, 32, 33, 128])
def test_guards(m):
    x = torch.empty((m, 5120), dtype=torch.int8, device="meta")
    w = torch.empty(gate18.PACKED, dtype=torch.int8, device="meta")
    scale = torch.empty(8704, dtype=torch.bfloat16, device="meta")
    token = torch.empty(m, dtype=torch.float32, device="meta")
    valid = 1 <= m <= 32
    assert gate18.eligible(m, SimpleNamespace(weight=w, packed_mm=1)) == valid
    with pytest.raises(ValueError, match="NPU" if valid else "number of rows"):
        gate18.check(x, w, scale, token, 0, 17)
    with pytest.raises(ValueError, match="core"):
        gate18.check(x, w, scale, token, 0, 0)
    with pytest.raises(ValueError, match="mode"):
        gate18.check(x, w, scale, token, 2, 10)


def test_restore_and_reject_mutations():
    root = Path(__file__).resolve().parent
    header = Path(os.environ.get("GATE18_HEADER", root / "w8a8_kernel.h"))
    if not header.is_file():
        pytest.skip("Set GATE18_HEADER to test restoration")
    delta = (root / "gate18.delta").read_bytes()
    lf, _ = generate_kernel.normalize(header.read_bytes())
    a = generate_kernel.restore(lf, delta, "gate18")
    assert a == generate_kernel.restore(lf.replace(b"\n", b"\r\n"), delta, "gate18")
    assert b"BM == 32" in a and b"nr * BN" in a and b"uint32_t pairs = Cols / 2" in a
    for bad_source, bad_delta in ((lf + b"\n", delta), (lf, delta + b"\n")):
        with pytest.raises(ValueError, match="SHA256"):
            generate_kernel.restore(bad_source, bad_delta, "gate18")


def test_zero_sign_detected():
    assert bench.differences(torch.tensor([0.0]), torch.tensor([-0.0])) == 1


def test_microbench_rejects_mismatch(monkeypatch):
    """Host-only stand-in exercises rejection, independent of device code."""
    args = bench.parse_args(["--rows", "3", "--rotate", "2", "--inputs", "3"])

    def raw(x, w, scale, token):
        return (x[:, :1].float() * token[:, None] * w).expand(-1, 8704).bfloat16()

    def act(y):
        a, b = y.float().chunk(2, -1)
        return (torch.nn.functional.silu(a) * b).bfloat16()

    def quant(v, dst_type):
        return v.to(dst_type), v.float().abs().amax(-1)

    def fake(x, w, scale, token, formula, cores):
        y = raw(x, w, scale, token)
        if formula == -1:
            return y
        return act(y) + int(cores == 10)

    monkeypatch.setitem(sys.modules, "infer_ops.ops.quant", SimpleNamespace(w8a8_quant_matmul=raw))
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_swiglu=act, npu_dynamic_quant=quant),
    )
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    monkeypatch.setattr(gate18, "run", fake)
    monkeypatch.setattr(gate18, "check", lambda *a: None)
    monkeypatch.setattr(bench, "timed", lambda ops, args: sorted(ops))
    result = bench.trial(args, "cpu", 3, [(1, 0), (2, 0)])
    assert result["matched"] == [17] and result["timings"] == ["div17", "original"]

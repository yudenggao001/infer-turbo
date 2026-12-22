# SPDX-License-Identifier: Apache-2.0
"""CPU verification of both scheduling variants, layouts and M=2048 guards."""

import importlib.util
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import bench
import generate_kernel
import pytest
import tail20
import torch

ROOT = Path(__file__).resolve().parent
PLANS = {19: (68, 34), 20: (68, 68), 40: (32, 16), 41: (32, 32)}


def blocks(plan):
    cols, stripe = PLANS[plan]
    height, cores = 16, 20
    width = 2 if cols == 68 else 1
    striped = (height * cols) // cores // stripe * stripe
    tail = (height * cols - striped * cores) // width
    for bid in range(cores):
        base = striped * cores + width * (tail // cores * bid + min(bid, tail % cores))
        count = striped + width * (tail // cores + int(bid < tail % cores))
        tiles = []
        for wave in range(count):
            index = base + wave - striped
            if wave < striped:
                index = (wave // stripe * cores + bid) * stripe + wave % stripe
            band = index // stripe
            tile = band % height * cols + band // height * stripe + index % stripe
            row, col = divmod(tile, cols)
            physical = (col // 2 + col % 2 * 34) if width == 2 else col
            tiles.append((row, col, physical))
        yield tiles


@pytest.mark.parametrize("plan", PLANS)
def test_unique_ownership_pairs_cache_and_scratch(plan):
    cols, stripe = PLANS[plan]
    all_blocks = list(blocks(plan))
    expected = Counter({56: 4, 54: 16}) if cols == 68 else Counter({26: 12, 25: 8})
    assert Counter(map(len, all_blocks)) == expected
    counts = Counter()
    for bid, tiles in enumerate(all_blocks):
        striped = 16 * cols // 20 // stripe * stripe
        wave = 0
        while wave < len(tiles):
            row, col, j = tiles[wave]
            size = min(2, len(tiles) - wave, cols - col, stripe - col % stripe)
            if wave < striped:
                size = min(size, stripe - wave % stripe)
            hit = wave and col % stripe and not (wave <= striped and wave % stripe == 0)
            if hit:
                assert row == tiles[wave - 1][0]
            if cols == 68:
                assert (col % 2, wave % 2, size) == (0, 0, 2)
                assert tiles[wave + 1] == (row, col + 1, j + 34)
            for side in range(size):
                r, c, channel = tiles[wave + side]
                assert (r, c) == (row, col + side)
                counts[r, channel] += 1
                last = (bid * 3 + (wave + side) % 3 + 1) * 128 * 128 * 4
                assert last <= 3932160
            wave += size
    assert counts == Counter((i, j) for i in range(16) for j in range(cols))


@pytest.mark.parametrize("plan", [19, 20])
def test_paired_bf16_gate_up(plan):
    torch.manual_seed(41920)
    acc = torch.randint(-(1 << 25), 1 << 25, (16, 68))
    token = torch.rand(16, 1) * 0.0003
    scale = (torch.rand(68) * 0.007).bfloat16()
    raw = (acc.float() * scale.float() * token).bfloat16()
    g, u = raw.float().chunk(2, dim=-1)
    expected = ((g / (1.0 + torch.exp(-g))) * u).bfloat16()
    actual = torch.full_like(expected, float("nan"))
    for tiles in blocks(plan):
        for (r, _, j), (s, _, k) in zip(tiles[::2], tiles[1::2], strict=True):
            gate = (acc[r, j].float() * scale[j].float() * token[r, 0]).bfloat16().float()
            up = (acc[s, k].float() * scale[k].float() * token[s, 0]).bfloat16().float()
            actual[r, j] = ((gate / (1.0 + torch.exp(-gate))) * up).bfloat16()
    assert bench.diff(expected, actual) == 0


@pytest.mark.parametrize("plan", [40, 41])
def test_contiguous_qkv_z(plan):
    raw = torch.arange(2048 * 4096, dtype=torch.int32).reshape(2048, -1)
    left = torch.full((2048, 2560), -1, dtype=torch.int32)
    right = torch.full((2048, 1536), -1, dtype=torch.int32)
    for tiles in blocks(plan):
        for row, _, col in tiles:
            target, local = (left, col) if col < 20 else (right, col - 20)
            for sub in range(2):
                i, j = row * 128 + sub * 64, local * 128
                stride = target.shape[1]
                view = target.as_strided((64, 128), (stride, 1), i * stride + j)
                view.copy_(raw[i : i + 64, col * 128 : col * 128 + 128])
    assert torch.equal(raw[:, :2560], left)
    assert torch.equal(raw[:, 2560:], right)
    assert right.view(2048, 12, 128).is_contiguous()


def test_bit_diff():
    assert (
        bench.diff(torch.zeros(4, dtype=torch.bfloat16), -torch.zeros(4, dtype=torch.bfloat16)) == 4
    )
    assert (
        bench.diff(torch.zeros(4, dtype=torch.float32), -torch.zeros(4, dtype=torch.float32)) == 4
    )
    with pytest.raises(AssertionError):
        bench.diff(torch.zeros(4), torch.full((4,), float("nan")))


@pytest.mark.parametrize("name", ["gate16", "qkv17"])
def test_options(monkeypatch, name):
    var = "QWEN_" + name.upper() + "_2048"
    monkeypatch.delenv(var, raising=False)
    assert tail20.selected(name) == 0
    for value in ("1", "2048", "-1", "true"):
        monkeypatch.setenv(var, value)
        with pytest.raises(ValueError):
            tail20.selected(name)
    for value in tail20.PLANS[name]:
        monkeypatch.setenv(var, str(value))
        assert tail20.selected(name) == value


def load_overlay(name, plan, monkeypatch):
    original = ROOT.parent.parent / "qwen-engine" / "kernels" / name
    if original.is_dir():
        monkeypatch.syspath_prepend(str(original))
    monkeypatch.syspath_prepend(str(ROOT / "overlay"))
    monkeypatch.setenv(f"QWEN_{name.upper()}_2048", str(plan))
    spec = importlib.util.spec_from_file_location(name, ROOT / "overlay" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert Path(mod._base.__file__).resolve().parent != ROOT / "overlay"
    monkeypatch.setattr(tail20, "prepare", lambda: None)
    return mod


@pytest.mark.parametrize("plan", [0, 19, 20])
def test_gate_overlay(plan, monkeypatch):
    mod = load_overlay("gate16", plan, monkeypatch)
    mock = SimpleNamespace(weight=torch.empty(mod.PACKED, device="meta"), packed_mm=True)
    for m in range(32770):
        assert mod.eligible(m, mock) == (mod._base.eligible(m, mock) or (m == 2048 and bool(plan)))
    monkeypatch.setattr(mod._base, "run", lambda *a: "base")
    monkeypatch.setattr(tail20, "gate", lambda *a: a[-1])
    for m in (2048, 2560, 8192):
        x = torch.empty((m, 5120), device="meta")
        assert mod.run(x, mock.weight, None, None, 0) == (plan if m == 2048 and plan else "base")
    mock.packed_mm = None
    assert not mod.eligible(2048, mock)
    if plan:
        monkeypatch.setattr(mod._base, "enabled", lambda: 1)
        with pytest.raises(ValueError):
            mod.enabled()


@pytest.mark.parametrize("plan", [0, 40, 41])
def test_qkv_overlay(plan, monkeypatch):
    mod = load_overlay("qkv17", plan, monkeypatch)
    mock = SimpleNamespace(
        weight=torch.empty(mod.PACKED, device="meta", dtype=torch.int8),
        scale=torch.empty(4096, device="meta", dtype=torch.bfloat16),
        packed_mm=True,
    )
    monkeypatch.setattr(mod._base, "prepare", lambda: lambda *a: "base")
    monkeypatch.setattr(tail20, "qkv", lambda *a: a[-1])
    proj = mod.Projection(mock, 2560)
    for m in range(32770):
        assert proj.eligible(m) == (mod._base.eligible(m) or (m == 2048 and bool(plan)))
    for m in (2048, 2433, 8192):
        x = torch.empty((m, 5120), device="meta")
        step = torch.empty(m, device="meta")
        expected = plan if m == 2048 and plan else "base"
        assert proj.from_quant(x, step, torch.bfloat16) == expected
        with pytest.raises(ValueError):
            proj.from_quant(x, step, torch.float16)


def test_per_aiv_storage():
    rows, cols = 64, 128
    cells = rows * cols
    bank = cells * 10 + (cols + rows * 9) * 4 + cols * 2
    assert bank % 32 == 0 and 2 * bank <= 192 * 1024
    assert cells // 64 == 128
    # The two column paired path keeps 5 activation panels and 6 half weights.
    assert 5 * 128 * 512 + 6 * 128 * 256 == 512 * 1024


def test_template_and_source():
    asm = (ROOT / "tail20.asc").read_text()
    for plan, (cols, stripe) in PLANS.items():
        tag = "gate" if cols == 68 else "qkv"
        assert f"tail20_{tag}{plan}<<<20" in asm
        assert f"Run<{cols * 128}, 5120, 128, 256, 6, 1, 3, {stripe}>" in asm
    assert asm.count("TAIL20_WS, 2048") == 4
    op = (ROOT / "tail20_op.cpp").read_text()
    assert "x.size(0) == 2048" in op
    assert "plan == 19 || plan == 20" in op and "plan == 40 || plan == 41" in op
    for name in tail20.PLANS:
        target = ROOT / (name + "_kernel.h")
        if target.is_file():
            assert generate_kernel.digest(target.read_bytes()) == generate_kernel.TARGETS[name][1]
        with pytest.raises(ValueError):
            generate_kernel.restore(b"bad header\n", (ROOT / (name + ".delta")).read_bytes(), name)

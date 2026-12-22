# SPDX-License-Identifier: Apache-2.0
"""Run with python -B -m pytest -q -p no:cacheprovider test_micro.py."""

from pathlib import Path
from types import SimpleNamespace

import bench
import mm22
import pytest
import torch


def order(k, bid, mode):
    panels = k // 256
    skew = bid * (1 if panels == 6 else 3) % panels
    for t in range(2 * panels):
        side = t % 2 if mode else int(t >= panels)
        p = t // 2 if mode else t - side * panels
        yield side, p, (p + skew) % panels


@pytest.mark.parametrize("shape", mm22.SHAPES)
def test_tiling(shape):
    n, k, _ = mm22.SHAPES[shape]
    src = Path(__file__).with_name("mm22.asc").read_text()
    assert f"mm22::Run<{n}, {k}>" in src
    assert f"mm22_{shape}<<<{n // 256}, nullptr, stream>>>" in src
    assert k * 32 + 8 * 128 * 256 <= 512 * 1024
    for mode in mm22.MODES.values():
        visited = set()
        for bid in range(n // 256):
            resident = {}
            for side, p, tile in order(k, bid, mode):
                j = 2 * bid + side
                addr = j * k * 128 + tile * 128 * 256
                assert 0 <= addr <= n * k - 128 * 256 and addr % (128 * 256) == 0
                visited.add(addr)
                if mode:
                    if not side:
                        resident[p % 2] = tile
                    else:
                        assert resident.pop(p % 2) == tile
            assert not resident
        assert len(visited) == n * k // (128 * 256)


@pytest.mark.parametrize("m", range(1, 33))
def test_aiv(m):
    half = (m + 1) // 2
    rows = []
    for sub in (0, 1):
        start = sub * half
        valid = max(0, min(half, m - start))
        assert valid <= 16 and (valid > 0 or m == sub == 1)
        rows.extend(range(start, start + valid))
    assert rows == list(range(m))


@pytest.mark.parametrize("k,m", [(5120, 8), (4352, 32), (1536, 1), (4352, 17)])
def test_numeric(k, m):
    gen = torch.Generator().manual_seed(k + m)
    n = 512
    x, step = bench.samples(m, k, True)
    w = torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=gen)
    w[0].fill_(-128)
    w[-1].fill_(127)
    packed = w.view(n // 128, 128, k // 32, 32).transpose(1, 2).contiguous()
    scale = ((0.25 + torch.rand(n, generator=gen)) / 127).bfloat16()
    ref = (((x.double() @ w.double().T).float() * scale.float()) * step[:, None]).bfloat16()
    bench.cpu_spot(x, packed, scale, step, ref)
    for mode in mm22.MODES.values():
        acc = torch.zeros(m, n, dtype=torch.int32)
        for bid in range(n // 256):
            for side, p, tile in order(k, bid, mode):
                j = 2 * bid + side
                b = packed[j, tile * 8 : tile * 8 + 8].transpose(0, 1).reshape(128, 256)
                a = x[:, tile * 256 : (tile + 1) * 256]
                # A 256-element INT8 dot product is exactly representable as FP32.
                delta = (a.float() @ b.float().T).int()
                if p == 0:
                    acc[:, j * 128 : (j + 1) * 128] = delta
                else:
                    acc[:, j * 128 : (j + 1) * 128] += delta
        y = ((acc.float() * scale.float()) * step[:, None]).bfloat16()
        bench.equal("sim", ref, y)


def test_negative_zero_is_observable():
    x = torch.tensor([0.0], dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        bench.equal("zero", x, -x)


def test_model_projection_layout():
    calls = []

    def project(*args):
        calls.append(args)
        return SimpleNamespace(weight=None, scale=None, packed_mm=True)

    cfg = SimpleNamespace(
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=48,
        linear_value_head_dim=128,
        layer_types=("linear_attention", "full_attention"),
    )
    reader = SimpleNamespace(cfg=cfg, project=project)
    for name in mm22.SHAPES:
        mm22.real_weights(reader, name, 1)
    assert calls == [
        (("layers.0.mlp.down_proj", 1),),
        (
            ("layers.0.linear_attn.in_proj_qkv", 0, (2048, 2048, 6144)),
            ("layers.0.linear_attn.in_proj_z", 0),
        ),
        (
            ("layers.1.self_attn.q_proj", 0),
            ("layers.1.self_attn.k_proj", 0, None, True),
            ("layers.1.self_attn.v_proj", 0, None, True),
        ),
        (("layers.1.self_attn.o_proj", 1),),
    ]


@pytest.mark.parametrize(
    "args", ["--rows 0", "--rows 33", "--rotate 17", "--rows 8 8", "--iters 0"]
)
def test_bad_options(args):
    with pytest.raises(SystemExit):
        bench.options(args.split())

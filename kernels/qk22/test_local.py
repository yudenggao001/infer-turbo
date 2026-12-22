# SPDX-License-Identifier: Apache-2.0
"""CPU address and arithmetic references. Device instruction rounding needs the probe."""

import re
from pathlib import Path

import probe
import pytest
import torch
import torch.nn.functional as F


class Ascend:
    @staticmethod
    def npu_rms_norm(x, weight, *, epsilon):
        assert x.is_contiguous()
        return (F.rms_norm(x.float(), (256,), weight.float(), epsilon).bfloat16(),)

    @staticmethod
    def npu_scatter_pa_kv_cache(*, key, value, key_cache, value_cache, slot_mapping, cache_mode):
        assert cache_mode == "Norm"
        for t, cache in ((key, key_cache), (value, value_cache)):
            cache.flatten(0, 1).index_copy_(0, slot_mapping, t)


class Arithmetic:
    @staticmethod
    def pack(x):
        # Mimic each DataCopy descriptor in units of 16 BF16 per block.
        rows = len(x)
        q = x.as_strided((rows, 6, 256), (3584, 32 * 16, 1))
        kv = (rows, 1, 256)
        return tuple(
            t.contiguous()
            for t in (
                q,
                x.as_strided(kv, (224 * 16, 256, 1), 12 * 256),
                x.as_strided(kv, (224 * 16, 256, 1), 13 * 256),
                x.as_strided(q.shape, q.stride(), 256),
            )
        )

    @staticmethod
    def rope(q, k, c, s):
        x = torch.cat((q.view(-1, 256), k.view(-1, 256)))
        a = x.as_strided((len(x), 32), (16 * 16, 1), 0).float()
        b = x.as_strided((len(x), 32), (16 * 16, 1), 32).float()
        tail = x.as_strided((len(x), 192), (16 * 16, 1), 64)
        c, s = c.float(), s.float()
        ac, bc, as_, nbs = [t.bfloat16().float() for t in (a * c, b * c, a * s, (-1.0 * b) * s)]
        out = torch.cat(((ac + nbs).bfloat16(), (bc + as_).bfloat16(), tail), dim=1)
        return out[: len(q) * 6].view_as(q), out[len(q) * 6 :].view_as(k)


@pytest.mark.parametrize("n", [1, 7, 8, 9, 63, 64, 65, 127, 129, 321, 673])
def test_exact_stages_and_pages(n):
    torch.set_num_threads(2)
    data = probe.case(n, "cpu", None, 43)
    coeff = probe.tables(data[4], data[5])

    def run(mode):
        return probe.snapshot(data, lambda: probe.forward(data, Ascend, Arithmetic, coeff, mode))

    want = run("base")
    assert len(want) == 11
    for mode in ("pack", "rope", "both"):
        have = run(mode)
        for k, v in want.items():
            assert torch.equal(v, have[k]), (k, mode)
    assert torch.equal(want["qr"][..., 64:], want["qn"][..., 64:])
    assert torch.equal(want["kr"][..., 64:], want["kn"][..., 64:])
    assert torch.equal(want["key_cache"].flatten(0, 1)[data[-3]], want["kr"][0])
    assert torch.equal(want["value_cache"].flatten(0, 1)[data[-3]], want["v"][0])


def test_single_rounding_would_fail():
    data = probe.case(113, "cpu", None, 112)
    q, k, _, _ = probe.split(data[0])
    c, s = data[4:6]
    qr, _ = Arithmetic.rope(q.contiguous()[0], k.contiguous()[0], *probe.tables(c, s))
    rounded_once = probe.original(q.float(), c.float(), s.float()).bfloat16()
    assert (qr != rounded_once[0]).any()
    assert torch.equal(qr.view(torch.int16), probe.original(q, c, s)[0].view(torch.int16))


@pytest.mark.parametrize("n", [1, 2048, 5120, 6912, 6913, 8192, 10240, 32768])
def test_block_domains(n):
    starts = [r for i in range(40) for r in range(i * 8, n, 40 * 8)]
    assert sorted(starts) == list(range(0, n, 8))
    qtiles = (6 * n + 63) // 64
    visited = []
    for core in range(40):
        for i in range(core, qtiles + (n + 63) // 64, 40):
            query = i < qtiles
            start = (i if query else i - qtiles) * 64
            end = min(6 * n if query else n, start + 64)
            offset = 0 if query else 6 * n
            visited.extend(range(offset + start, offset + end))
    assert sorted(visited) == list(range(7 * n))


def test_dispatcher_schemas():
    src = Path(__file__).with_name("qk22_op.cpp").read_text(encoding="utf8")
    schemas = re.findall(r'm.def\("([^"]+)"\)', src)
    assert [torch._C.parse_schema(t).name for t in schemas] == ["pack", "rope"]

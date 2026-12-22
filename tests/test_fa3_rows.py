"""Exercise the NPU adapter contracts on CPU with visible-token sentinels."""

import sys
from types import SimpleNamespace

import pytest
import torch

from .fa3_rows import FA3, compare, contexts, probe, report


def data(n=2):
    # Only the last visible value is read by this stub. Strided expansion
    # keeps the CPU test small even for the long-context page fixtures.
    q = torch.randn(n, 16, 6, 256, generator=torch.Generator().manual_seed(45)).bfloat16()
    table = torch.arange(n * 163, dtype=torch.int32).view(n, -1).flip(0)
    values = (torch.arange(n * 163 * 128) % 127).bfloat16()
    v = values.view(-1, 128, 1).expand(-1, -1, 256)
    return q, v, v, table, torch.ones(1, 1, dtype=torch.bool)


class Stub:
    def __init__(self):
        self.widths = []

    @staticmethod
    def answer(query, v, table, offsets, ends):
        parts = []
        for i, end in enumerate(ends):
            lo, hi = offsets[i : i + 2]
            if not hi - lo:
                assert end == 0
                continue
            visible = torch.arange(end - hi + lo, end)
            values = v[table[i, visible // 128].long(), visible % 128]
            parts.append(query[lo:hi] + values.reshape(-1, 1, 256))
        return torch.cat(parts)

    def get_scheduler_metadata(self, **kwargs):
        assert kwargs["num_heads_q"] == 6 and kwargs["num_heads_kv"] == 1
        assert kwargs["headdim"] == 256 and kwargs["page_size"] == 128
        assert kwargs["max_seqlen_k"] == 128 * 163
        assert kwargs["qkv_dtype"] == torch.bfloat16 and kwargs["causal"]
        assert kwargs["batch_size"] == kwargs["cache_seqlens"].numel()
        return kwargs["cache_seqlens"].clone()

    def flash_attn_with_kvcache(self, q, k, v, **kw):
        assert k.shape == v.shape and k.shape[1:] == (128, 1, 256)
        assert kw["num_splits"] == 1 and kw["causal"] and kw["softmax_scale"] == 1 / 16
        ends = kw["cache_seqlens"]
        assert torch.equal(ends, kw["scheduler_metadata"])
        width = kw["max_seqlen_q"]
        self.widths.append((len(ends), width))
        cu = kw["cu_seqlens_q"]
        assert cu.dtype == ends.dtype == kw["page_table"].dtype == torch.int32
        assert cu.tolist() == list(range(0, len(q) + 1, width))
        return self.answer(q, v, kw["page_table"], cu.tolist(), ends.tolist())

    def npu_fused_infer_attention_score(self, q, k, v, **kw):
        out = self.answer(
            q, v, kw["block_table"], [0, *kw["actual_seq_lengths"]], kw["actual_seq_lengths_kv"]
        )
        return out, None


def test_fixture_and_adapters(monkeypatch):
    ops = Stub()
    monkeypatch.setitem(sys.modules, "torch_npu", ops)
    args = SimpleNamespace(sweep=False, widths=[8, 16], single=True, splits=[1], no_time=True)
    rows = list(probe(data(), args, ops))
    assert len(rows) == 12
    assert {r["w"] for r in rows} == {1, 8, 16}
    assert all(x["bad_elements"] == 0 for r in rows for x in r["checks"].values())
    assert ops.widths.count((1, 1)) == 5 * 2 * 16
    assert ops.widths.count((2, 1)) == 5 * (16 + 1)
    assert ops.widths.count((2, 8)) == ops.widths.count((2, 16)) == 5


def test_fixed_addresses():
    f = FA3(data(), 1, Stub())
    out = f.run([16, 80])
    ptr = (f.meta.data_ptr(), f.lens.data_ptr())
    later = f.run([32, 192])
    assert ptr == (f.meta.data_ptr(), f.lens.data_ptr())
    assert not torch.equal(out, later)
    assert torch.equal(out, f.run([16, 80]))
    assert f.lens.tolist() == [32, 96]


def test_reports_one_value_and_non_matching_metadata():
    q = torch.ones(2, 16, 6, 256, dtype=torch.bfloat16)
    wrong = q.clone()
    wrong[1, 12, 0, 42] = 0
    assert report([compare(q, wrong), compare(q, q)]) == {
        "bad_positions": 1,
        "bad_elements": 1,
        "bad_cases": 1,
        "max_abs": 1.0,
    }
    with pytest.raises(AssertionError):
        compare(q, wrong.float())
    with pytest.raises(AssertionError):
        compare(q, wrong[:1])


def test_sweep_fits_cache():
    cases = contexts(8, True)
    assert len({s[0] % 128 for s in cases}) == 128
    assert max(max(x) for x in cases) + 16 <= 20736

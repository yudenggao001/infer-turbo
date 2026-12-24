"""Switch proposers while preserving target state, including slot reuse."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from qwen_engine.model import Model, Runner, use_dspark
from qwen_engine.rs_prefill import _draft_spans
from tests.dspark_lead import RouteAudit
from tests.test_dspark import checkpoint
from tests.tiny import tiny


def hybrid(tmp_path, monkeypatch, lead=0, route=0):
    monkeypatch.setenv("QWEN_DSPARK_LEAD", str(lead))
    monkeypatch.setenv("QWEN_DSPARK_ROUTE", str(route))
    return Model(
        tiny(tmp_path / "target", mtp=True, quant=True),
        draft=7,
        dspark=checkpoint(tmp_path / "dspark"),
        slots=2,
        max_length=256,
        mtp_prefill_kv=True,
    )


@pytest.mark.parametrize("lead,route", [(1, 0), (2, 0), (0, 4), (0, -1)])
def test_switch_and_reuse(tmp_path, monkeypatch, lead, route):
    with monkeypatch.context() as mp:
        m = hybrid(tmp_path, mp, lead, route)
    ordinary = Runner(Model(tmp_path / "target", slots=2, max_length=256))
    rows = [1, 0]
    prompts = torch.arange(250).reshape(2, 125) % 127
    ref = ordinary.prefill(rows, prompts, [0, 0])
    for _ in range(20):
        for a, b in zip(ref, ordinary.decode(rows), strict=True):
            a.extend(b)
    r = Runner(m)
    for _ in range(2):
        assert r.prefill(rows, prompts[:, :9], [0, 0], prompts[:, 9:10]) is None
        got = r.prefill(rows, prompts[:, 9:], [9, 9])
        if lead:
            assert (r.pending[:, 1 + lead :] % 4 == 0).all()
        with patch.object(m.dspark, "propose", wraps=m.dspark.propose) as propose:
            # First force a full hit on both rows, then two immediate misses.
            for i, row in enumerate(rows):
                r.pending[row, 1:] = torch.tensor(ref[i][1:8])
            for step in range(16):
                if step == 1:
                    for i, row in enumerate(rows):
                        r.pending[row, 1] = (ref[i][len(got[i])] + 1) % 128
                for dst, part in zip(got, r.decode(rows), strict=True):
                    dst.extend(part)
                if step == 1 and route:
                    assert propose.call_count == 1
                if min(map(len, got)) >= 20:
                    break
            assert [x[:20] for x in got] == [x[:20] for x in ref]


def test_suffix_markov_uses_final_lead(tmp_path, monkeypatch):
    m = hybrid(tmp_path, monkeypatch, lead=2)
    r = Runner(m)
    r.prefill([0], torch.tensor([[1, 2, 3]]), [0])
    s = m.dspark
    s.head.zero_()
    s.w1.zero_()
    s.w2.zero_()
    s.w1[13, 0] = 1
    s.w2[3, 0] = 1
    anchor = torch.tensor([[5]])
    out = s.propose([0], [3], anchor, torch.tensor([[9, 13]]))
    assert out.tolist() == [[9, 13, 12, 0, 0, 0, 0]]
    with pytest.raises(ValueError, match="lead"):
        s.propose([0], [3], anchor, anchor)


def test_packed_hybrid(tmp_path, monkeypatch):
    r = Runner(hybrid(tmp_path, monkeypatch, lead=2))
    r.prefill([1, 0], torch.tensor([[1, 2, 3, 4, 5]]), [0, 0], lengths=[2, 3])
    packets = r.pending.clone()
    for i, prompt in enumerate([[3, 4, 5], [1, 2]]):
        r.prefill([i], torch.tensor([prompt]), [0])
        assert torch.equal(r.pending[i], packets[i])


@pytest.mark.parametrize("lead,route", [(2, -1), (0, 9), (0, -9), (3, 0)])
def test_invalid_modes(tmp_path, monkeypatch, lead, route):
    with pytest.raises(ValueError, match="QWEN_DSPARK"):
        hybrid(tmp_path, monkeypatch, lead, route)


def test_batch_vote_and_visible_rows():
    assert use_dspark(5, [8, 2])
    assert not use_dspark(5, [32, 1])
    assert use_dspark(-1, [1, 1])
    assert not use_dspark(-1, [1, 2])
    batch = SimpleNamespace(starts=[0], ids=torch.zeros(32))
    halves = [SimpleNamespace(batch=SimpleNamespace(ids=torch.zeros(8))) for _ in range(4)]
    window = SimpleNamespace(history_segments=lambda starts, n: [(0, 3), (22, n)])
    _draft_spans(batch, halves, window)
    assert [getattr(h, "ds_keep", None) for h in halves] == [(0, 3), (0, 0), (6, 8), None]


def test_route_accounting_counts_real_consumption(tmp_path, monkeypatch):
    r = Runner(hybrid(tmp_path, monkeypatch, route=4))
    audit = RouteAudit(r)
    rows = [1, 0]
    r.prefill(rows, torch.tensor([[1, 2, 3], [4, 5, 6]]), [0, 0])
    # Test the switch in both directions. An early stop consumes only two
    # accepted tokens on one row, despite all seven matching the target.
    with patch("qwen_engine.model.verify", return_value=([list(range(8))] * 2, [8, 8])):
        r.decode(rows)
    audit.emit(1, 2)
    audit.emit(0, 8)
    # Reuse slot 1 before any of its parallel proposals were consumed.
    r.prefill([1], torch.tensor([[7, 8]]), [0])
    with patch("qwen_engine.model.verify", return_value=([list(range(8))] * 2, [2, 1])):
        r.decode(rows)
    audit.emit(1, 2)
    audit.emit(0, 1)
    c = audit.counts
    assert not audit.credit
    assert c["prefill_mtp"] == 2 and c["decode_mtp"] == c["decode_dspark"] == 1
    assert c["mtp_verified"] == 15 and c["mtp_emitted"] == 10
    assert c["dspark_rows"] == c["dspark_miss"] == 1
    assert c["dspark_emitted"] == 0 and c["corrections"] == 3


def test_fixed_route_accounting(tmp_path, monkeypatch):
    r = Runner(hybrid(tmp_path, monkeypatch, lead=2))
    audit = RouteAudit(r)
    r.prefill([0], torch.tensor([[1, 2, 3]]), [0])
    with patch("qwen_engine.model.verify", return_value=([list(range(8))], [7])):
        r.decode([0])
    audit.emit(0, 3)
    c = audit.counts
    assert c["prefill_fixed"] == c["decode_fixed"] == c["fixed_rows"] == 1
    assert c["mtp_verified"] == c["mtp_emitted"] == 2
    assert c["dspark_verified"] == 4 and c["dspark_emitted"] == 1
    assert c["corrections"] == 0

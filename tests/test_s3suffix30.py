from types import SimpleNamespace as NS

import pytest
import torch

from tests import s3suffix30 as s


def test_compare():
    p = torch.tensor([0.0, 1.0], dtype=torch.bfloat16)
    q = s.as_bits(p)
    first = (q, q, q)
    x = {"target_hidden_bf16": [42], "verification_and_acceptance": [9], "packets": 1}
    ref = (first, x, [3], [])
    p[0] = -0.0
    modified = s.as_bits(p)
    assert not torch.equal(q, modified)
    assert all(s.same_record(ref, ref).values())
    out = s.same_record(ref, ((q, q, modified), dict(x, packets=2), [3], []))
    assert [k for k, v in out.items() if not v] == ["draft_v", "packets"]
    assert s.same_record(ref, ((q,), None, None, [42])) == {"first_packets": True}
    assert not s.same_record(ref, ((modified,), None, None, []))["first_packets"]
    with pytest.raises(ValueError):
        s.same_record(ref, ((modified, q), None, None, []))


def test_dispatch_stats():
    x = s.stats([[10.0, 18.0], [9.0, 17.0], [7.0, 16.0], [12.0, 18.0]])
    assert x["control_ms"] == 29.0
    assert x["suffix_ms"] == 24.5
    assert x["saved_ms"] == 4.5
    assert x["median_saved_ms"] == 2.25
    assert x["improved"] == 2
    with pytest.raises(ValueError):
        s.stats([[], [], [], []])
    with pytest.raises(ValueError):
        s.stats([[1], [1], [1], []])


def test_instrumentation():
    graph = NS(replay=lambda n: n + 1)
    suffix = NS(replay=lambda n: n - 1)
    m = NS(graphs={("short", 1, 66): graph, ("prefill_draft", 1, 7): suffix})
    original = graph.replay
    with s.ExitStack() as hooks:
        hits = s.instrument(hooks, m)
        assert graph.replay(3) == 4
        assert suffix.replay(1) == 0
        assert hits == {"short": 1, "prefill_draft": 1}
    assert graph.replay is original


def test_sweep(monkeypatch, capsys):
    m = NS(rank=0, device="cpu", graphs={("short", 1, 48): True})

    def play(model, rows, mode, audit, full=False):
        row = s.as_bits(torch.zeros(1))
        if audit:
            return (row, row, row), {"packets": 1, "positions": 64}, [[1, 2]] * 8, []
        return (row,), None, None, [3 + mode] * len(rows)

    monkeypatch.setattr(s, "play", play)
    monkeypatch.setattr(s.dist, "all_reduce", lambda *a, **kw: None)
    s.sweep(m, [([{"prompt": [1] * 48}] * 8, None)] * 2, True)
    import json

    log = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert log[0]["verification_positions"] == 128
    assert log[0]["first_columns"] == 128
    assert log[0]["delivered_positions"] == 32
    assert log[-1]["requests"] == 16
    assert log[-1]["saved_ms"] == -16

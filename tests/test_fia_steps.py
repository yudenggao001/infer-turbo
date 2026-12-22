import json
import os
import weakref
from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest
import torch

from tests import fia_steps as s


class FakeRunner:
    def __init__(self, packets):
        self.packets = iter(packets)

    def decode(self, active):
        expected, results = next(self.packets)
        assert active == expected
        return results


def simulate(seq=None, bad=None, interval=1):
    state = s.Comparison(2, 5, seq)
    packets = [
        ([0, 1], [[11111, 11112], [22221, 22222, 22223, 22224, 99991]]),
        ([0], [[11113, 11114, 99992]]),
    ]
    if bad == 1:
        packets[0][1][1][1] = 88888
    state.append([0, 1], [[88888 if bad == 0 else 11110], [22220]], prefill=True)
    status = []
    state.decode(FakeRunner(packets), lambda *v: status.append(v), interval)
    return state, status


def test_all_positions_and_ragged_tail():
    ref, _ = simulate()
    assert ref.sequences == [
        [11110, 11111, 11112, 11113, 11114],
        [22220, 22221, 22222, 22223, 22224],
    ]
    state, status = simulate(ref.sequences)
    stats = state.stats()
    assert status == [(False, False), (False, False), (False, True)]
    assert state.sequences is None and stats["matches_step1"]
    assert stats["first_indices"] == [None, None]
    assert stats["positions"] == 10
    assert stats["steps_by_batch"] == {2: 1, 1: 1}
    assert "11110" not in json.dumps(stats)
    assert "22221" not in json.dumps(stats)


@pytest.mark.parametrize(
    "bad,interval,steps,rows",
    [(0, 16, 0, [1, 1]), (1, 1, 1, [3, 5]), (1, 16, 2, [5, 5])],
)
def test_first_failure_never_counts_as_pass(bad, interval, steps, rows):
    ref, _ = simulate()
    state, status = simulate(ref.sequences, bad, interval)
    result = state.stats()
    assert status[-1][0]
    assert result["spec_steps"] == steps
    assert result["per_row"] == rows
    assert not result["matches_step1"]
    assert result["observed_mismatches"] == 1
    assert result["first_divergence"] == {
        "row": bad,
        "index": 2 * bad,
        "spec_step": bad,
    }
    assert "88888" not in json.dumps(result)


def test_table_is_identical_to_long_parity():
    layout = NS(block=128, num_blocks=1152, blocks=torch.ones(8, 593, dtype=torch.int32))
    m = NS(device="cpu", layout=layout, draft=15)
    table, stride = s.table_for(m, 4, 8192, 8192)
    assert stride == 129
    assert torch.equal(table[:4, :129].flatten(), torch.arange(516, dtype=torch.int32))
    assert not table[4:].any() and not table[:, 129:].any()
    layout.num_blocks = 515
    with pytest.raises(ValueError):
        s.table_for(m, 4, 8192, 8192)


class Graph:
    def __init__(self, model, kind, n, width, stream, update):
        self.update = update
        if kind == "draft":
            self.inputs = NS(target=False)
            self.b = NS()
            self.tasks = [None] * model.mtp_steps
            return
        assert int(os.environ["QWEN_FIA_STEP"]) == model.fia_step
        b = self.b = s.Batch.__new__(s.Batch)
        b.rows = list(range(n))
        b.starts = [1] * n
        b.accepted = torch.ones(n)
        b.ids = torch.zeros(n, width)
        b.block_table = torch.zeros(n, 593)
        b.prepare_fia(20, model.fia_step)
        self.inputs = NS(batch=b, target=True)
        self.verification = object()
        kw = {
            "actual_seq_lengths": b.fia_ends,
            "actual_seq_lengths_kv": b.fia_lengths,
            "block_table": b.fia_table,
            "sparse_mode": 0 if model.fia_step == 1 else 3,
            "atten_mask": None if model.fia_step == 1 else object(),
        }
        self.tasks = [(None, None, kw, None)] * 16


def test_metadata_stale_and_graph_lifetime(monkeypatch):
    def capture(model, sizes):
        for b in sizes:
            for kind in ("target", "draft"):
                model.graphs[kind, b, 16] = Graph(model, kind, b, 16, None, object())

    layout = NS(
        capture=None,
        steps=torch.arange(128),
        device="cpu",
        blocks=torch.zeros(8, 4),
        pooled=False,
        capacity=128,
        cos=torch.ones(128, 2),
        sin=torch.ones(128, 2),
        pages=torch.zeros(8, 16),
        draft=15,
    )
    model = NS(
        graphs={},
        mtp_steps=2,
        fia_rows=20,
        layout=layout,
        device="cpu",
        cfg=NS(layer_types=["full_attention"] * 16),
        forward=lambda b: None,
    )
    monkeypatch.setenv("QWEN_FIA_STEP", "1")
    monkeypatch.setattr(s, "capture", capture)
    monkeypatch.setattr(s, "DecodeGraph", Graph)
    monkeypatch.setattr(
        torch,
        "npu",
        NS(stream=lambda stream: nullcontext(), synchronize=lambda: None),
        raising=False,
    )
    s.switch(model, 4, 1, None)
    drafts = [model.graphs["draft", n, 16] for n in range(1, 5)]
    for step in s.STEPS[1:]:
        refs = [weakref.ref(model.graphs["target", n, 16]) for n in range(1, 5)]
        s.switch(model, 4, step, None)
        assert all(ref() is None for ref in refs)
        assert drafts == [model.graphs["draft", n, 16] for n in range(1, 5)]
        assert len(model.graphs) == 8
        target = model.graphs["target", 4, 16]
        target.b.starts = [8237, 8310, 8240, 8280]
        with pytest.raises(RuntimeError, match="metadata"):
            s.check_graphs(model, 4, step)
        target.tasks[0][2]["actual_seq_lengths_kv"] = target.b.visible_lengths()
        s.check_graphs(model, 4, step)
        del target


def test_leaked_target_is_detected():
    class Marker:
        pass

    old = Marker()
    model = NS(graphs={("target", 1, 16): old})
    with pytest.raises(RuntimeError, match="referenced"):
        s.release_targets(model, 1)

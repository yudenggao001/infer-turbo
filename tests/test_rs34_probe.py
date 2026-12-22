"""Exercise the actual RS wave scheduler with a synthetic main-stream clock."""

import json
from contextlib import ExitStack
from io import StringIO
from types import SimpleNamespace as NS

import pytest

from qwen_engine import rs_last, rs_prefill
from tests.rs34_probe import SPANS, Probe, lane_metrics, report


class Clock:
    t = 0
    ready = -1

    def current_stream(self):
        return self

    def wait_stream(self, other):
        assert self is other

    def Event(self, enable_timing):
        assert enable_timing
        event = NS()

        def record(stream):
            assert stream is self
            event.t = self.t

        def elapsed_time(end):
            assert event.t <= end.t <= self.ready
            return end.t - event.t

        event.record, event.elapsed_time = record, elapsed_time
        return event


def synthetic(monkeypatch, mode):
    clock, log = Clock(), StringIO()

    class Half:
        def __init__(self, start, width):
            self.batch = NS(starts=[start], ids=NS(size=lambda i: width))
            self.pending = None

        def take(self):
            clock.t += 0.25

        def attention(self, layer):
            if self.pending:
                self.take()
            clock.t += 2

        def mlp(self, layer):
            self.take()
            clock.t += 3

        def submit(self, *args):
            self.pending = True

    class Last:
        def attention(self, h, attn, i):
            h.take()
            clock.t += 2

        def finish(self, x, halves, layer):
            halves[-1].take()
            clock.t += 4
            halves[-1].take()
            return 19

    class Prime:
        def __init__(self):
            self.graph = NS(replay=self._replay)

        def _replay(self):
            clock.t += 12

        def replay(self):
            clock.t += 5
            self.graph.replay()

    prime = Prime()
    template = NS(rs_segments=[], rs_last=(128, 4096))
    m = NS(
        cfg=NS(layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 16),
        tp=4,
        rank=0,
        graphs={("prime", 1, 20480): prime},
        layers=[NS(attn=True, pre=True, post=True)] * 64,
        rs_prefill="1",
        rs_slice=6912,
        rs_order="wave",
        rs_parallel=True,
        rs_last=True,
        rs_plan=NS(template=template, matches=lambda *args: True),
        rs_stream=clock,
        rs_alternate=clock,
    )

    def forward(batch):
        clock.t += 11
        return rs_prefill.forward(m, None, batch)

    m.forward = forward

    def prefill(*args, **kwargs):
        clock.t += 9
        assert m.forward(template) == 19
        clock.t += 6
        prime.replay()
        clock.ready = clock.t
        clock.t += 13
        return object()

    def decode():
        clock.ready = clock.t
        return 23

    runner = NS(prefill=prefill, decode=decode, model=m)
    monkeypatch.setattr(rs_prefill, "torch", NS(npu=clock))
    monkeypatch.setattr(rs_prefill, "_Half", Half)
    monkeypatch.setattr(rs_prefill, "_parts", lambda *args: (1, [Half(*s) for s in SPANS]))
    monkeypatch.setattr(rs_last, "plan", lambda *args: Last())
    monkeypatch.setattr(rs_last, "Last", Last)
    return runner, log, Probe(m, log, clock, mode, 1, 3)


@pytest.mark.parametrize("mode", ["coarse", "lanes", "mix"])
def test_real_wave_separation(monkeypatch, mode):
    runner, log, probe = synthetic(monkeypatch, mode)
    original = runner.prefill
    with ExitStack() as stack:
        probe.install(stack, runner, rs_prefill, rs_last)
        for i in range(5):
            assert runner.prefill([2], None, [0]) is not None
            if i:
                assert runner.decode() == 23
    assert runner.prefill is original
    items = [json.loads(line) for line in log.getvalue().splitlines()]
    assert [item["formal"] for item in items] == [0, 1, 2, 3]
    for i, item in enumerate(items):
        assert item["rs_ms"] == 3 * (64 * 2 + 63 * 3) + 4 + 380 * 0.25
        assert item["graph_ms"] == 12 and item["stage_ms"] == 5
        assert item["post_ms"] == 13
        assert item["device_ms"] == sum([9, 11, item["rs_ms"], 6, 5, 12, 13])
        if mode == "coarse" or mode == "mix" and i in (0, 3):
            assert "lanes" not in item
            continue
        assert item["main_ms"] + item["wait_ms"] == item["rs_ms"]
        assert item["wait_ms"] == 380 * 0.25 and item["compact_wait_ms"] == 0.5
        assert item["compact_ms"] == 4.5
        assert [lane["rows"] for lane in item["lanes"]] == [6912, 6912, 6656]
        for lane in item["lanes"]:
            assert lane["wait_ms"] == 126 * 0.25
            assert lane["gdn_ms"] == 48 * 2
            assert lane["fia_ms"] == 16 * 2
            assert lane["mlp_ms"] == 63 * 3


def test_misaligned_wave_and_missing_path_rejected(monkeypatch):
    with pytest.raises(ValueError, match="order"):
        lane_metrics([("first", 2, 0)], 0, 0, [])
    runner, _, probe = synthetic(monkeypatch, "lanes")
    runner.model.rs_plan.matches = lambda *args: False
    with ExitStack() as stack:
        probe.install(stack, runner, rs_prefill, rs_last)
        with pytest.raises(ValueError, match="rejects"):
            runner.prefill([1], None, [0])


def test_report_requires_complete_tp4(tmp_path, monkeypatch, capsys):
    runner, log, probe = synthetic(monkeypatch, "lanes")
    with ExitStack() as stack:
        probe.install(stack, runner, rs_prefill, rs_last)
        runner.prefill([0], None, [0])
        runner.decode()
    item = json.loads(log.getvalue())
    for rank in range(4):
        item["rank"] = rank
        (tmp_path / f"row.rank{rank}.jsonl").write_text(json.dumps(item))
    report(tmp_path / "row")
    assert "lanes" in capsys.readouterr().out
    (tmp_path / "row.rank2.jsonl").write_text("")
    with pytest.raises(ValueError, match="Unaligned"):
        report(tmp_path / "row")

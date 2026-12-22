"""Check wave accounting, fencing and alignment without NPU runtime."""

import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tests.s4rs45_probe import PEAKS, RETRY, Probe, difference, memory, read, report, wave_metrics


class NPU:
    now = fence = attempts = 0

    def current_stream(self):
        return self

    def memory_stats(self):
        self.attempts += 1
        return {RETRY: self.attempts, PEAKS[0]: self.attempts * 100, PEAKS[1]: self.attempts * 120}

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self, stream):
            stream.now += 1
            self.t, self.stream = stream.now, stream

        def elapsed_time(self, next_event):
            assert self.t <= next_event.t <= self.stream.fence
            return next_event.t - self.t


def run(prefix, rank, mode):
    npu = NPU()
    cfg = NS(layer_types=["linear_attention"] * 48 + ["full_attention"] * 16)
    model = NS(
        rank=rank,
        tp=4,
        rs_prefill="1",
        rs_last=False,
        lookup=False,
        expand=False,
        mtp_steps=7,
        rs_order="wave",
        cfg=cfg,
        top1=lambda h, proposal=False: h,
        propose=lambda: model.top1(None, proposal=True),
    )

    class Half:
        def __init__(self, width):
            self.batch = NS(ids=NS(numel=lambda: width))
            self.pending = None

        def submit(self):
            self.pending = True

        def take(self):
            assert self.pending

    def forward(widths):
        _, lanes = rs._parts(widths)
        for stage in range(128):
            for lane in lanes:
                if stage:
                    lane.take()
                lane.submit()
        for lane in lanes:
            lane.take()

    rs = NS(_Half=Half, _parts=lambda w: (1, [Half(x) for x in w]), forward=forward)

    def prefill(rows, ids, starts, *, lengths):
        if ids.widths:
            rs.forward(ids.widths)
        model.top1(None)
        model.propose()
        npu.fence = npu.now
        return [[1]] * len(rows)

    def decode():
        npu.fence = npu.now

    runner = NS(model=model, prefill=prefill, decode=decode)
    with ExitStack() as stack:
        target = stack.enter_context(Path(f"{prefix}.rank{rank}.jsonl").open("x"))
        probe = Probe(model, npu, target, mode, 1, 3)
        probe.install(stack, runner, rs)
        for _ in range(2):
            runner.prefill([1], NS(widths=[], size=lambda d: 3), [0])
            runner.decode()
            # Two consecutive prefills reuse event storage before decode.
            runner.prefill([0], NS(widths=[6, 6], size=lambda d: 12), [0])
            runner.prefill([1, 2], NS(widths=[5, 7, 6]), [0, 0], lengths=[7, 11])
            runner.decode()
    assert runner.prefill is prefill


@pytest.mark.parametrize("mode", ["lanes", "coarse"])
def test_report(tmp_path, mode):
    prefix, trace = tmp_path / "a", tmp_path / "http.jsonl"
    for rank in range(4):
        run(prefix, rank, mode)
    with trace.open("x") as f:
        for i in (1, 2):
            events = [{"phase": "prefill", "sizes": sizes} for sizes in ([12], [7, 11])]
            summary = {"round": i, "complete": True, "prefill_calls": 2, "arrivals": 3}
            f.write(json.dumps({"summary": summary, "events": events}) + "\n")
    rounds = report(prefix, trace)["rounds"]
    assert len(rounds) == 2
    for r in rounds:
        assert len(r["prefills"]) == 2
        assert r["prefills"][0]["tokens"] == 12
        assert r["ranks"][0]["num_alloc_retries_delta"] == 2
        assert r["ranks"][0]["retries_including_intervening_decodes"] == 3
        assert r["prefills"][1]["widths"] == [5, 7, 6]
        assert r["prefills"][1][PEAKS[0]] == [600 * r["round"]] * 4
    records = read(f"{prefix}.rank0.jsonl")
    assert len(records) == 6
    assert records[0]["non_rs_ms"] > 0 and records[0]["rs_ms"] == 0
    for sample in records[1:3]:
        assert sample["device_ms"] == sum(
            sample[k] for k in ("setup_ms", "rs_ms", "head_ms", "draft_ms", "post_ms")
        )
        if mode == "lanes":
            n = len(sample["widths"])
            assert sample["take_count"] == sample["wait_ms"] == 128 * n
            assert sample["join_wait_ms"] == n
            assert sample["rs_ms"] == sum(
                sample[k]
                for k in (
                    "parts_ms",
                    "mlp_ms",
                    "gdn_ms",
                    "fia_ms",
                    "wait_ms",
                    "between_ms",
                    "join_ms",
                )
            )
        else:
            assert "wait_ms" not in sample
    trace.write_text(trace.read_text().replace('"sizes": [12]', '"sizes": [13]'))
    with pytest.raises(ValueError, match="HTTP trace"):
        report(prefix, trace)
    Path(f"{prefix}.rank2.jsonl").write_text("")
    with pytest.raises(ValueError, match="No completed"):
        report(prefix, trace)


def test_missing_stats_are_unknown():
    assert memory(NS())[RETRY] is None
    assert difference(None, 12) is None
    with pytest.raises(ValueError):
        difference(3, 1)


def test_reject_wrong_wave():
    with pytest.raises(ValueError, match="Unexpected RS"):
        wave_metrics([("ready", 0, 1, 1)], (0, 0), 2, [5, 7], ["gdn_ms"])


def test_trace_creation(tmp_path):
    from tests.s4rs45_probe import _open_private

    log = tmp_path / "test.jsonl"
    with _open_private(log) as sink:
        sink.write("{}")
    assert log.read_text(encoding="utf-8") == "{}"
    with pytest.raises(FileExistsError):
        _open_private(log)

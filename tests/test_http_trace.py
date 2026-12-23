"""Local-only checks. Simulate the reset handler without opening a server."""

import hashlib
import json
from io import BytesIO
from queue import Full
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from qwen_engine import http_trace, server
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests.test_burst import Recorder
from tests.tiny import tiny


def reset(s):
    req = SimpleNamespace(
        path="/reset_prefix_cache",
        headers={"Content-Length": "2"},
        rfile=BytesIO(b"{}"),
        reply=Mock(),
    )
    server.handler(s, None, None).do_POST(req)
    assert req.rfile.tell() == 2
    req.reply.assert_called_once_with(200, {"success": True, "prefix_cache": False})


@pytest.mark.parametrize("size", [None, "0", "-1", "bad", "3", str(16 * 1024 * 1024 + 1)])
def test_reset_request_length(size):
    scheduler = Mock()
    req = SimpleNamespace(
        path="/reset_prefix_cache",
        headers={} if size is None else {"Content-Length": size},
        rfile=BytesIO(),
        reply=Mock(),
    )
    server.handler(scheduler, None, None).do_POST(req)
    if size in (None, "0"):
        req.reply.assert_called_once_with(200, {"success": True, "prefix_cache": False})
        scheduler.reset_trace.assert_called_once_with()
    else:
        assert req.reply.call_args.args[0] == 400
        scheduler.reset_trace.assert_not_called()


def drain(s):
    for _ in range(100):
        s.step()
        if not s.live and not s.deferred and s.incoming.empty():
            return
    raise AssertionError("Stuck scheduler")


@pytest.fixture
def path(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    monkeypatch.setenv("QWEN_HTTP_TRACE", str(path))
    monkeypatch.setenv("QWEN_HTTP_TRACE_REQUESTS", "3")
    return path


def test_optional_exclusive_and_sized(path, monkeypatch):
    monkeypatch.delenv("QWEN_HTTP_TRACE_REQUESTS")
    with pytest.raises(ValueError, match="REQUESTS"), server.http_scheduler(Recorder(), 8):
        pass
    monkeypatch.delenv("QWEN_HTTP_TRACE")
    with server.http_scheduler(Recorder(), 8) as s:
        assert type(s) is Scheduler
        reset(s)
    assert not path.exists()
    monkeypatch.setenv("QWEN_HTTP_TRACE", str(path))
    monkeypatch.setenv("QWEN_HTTP_TRACE_REQUESTS", "2")
    path.write_text("existing")
    with pytest.raises(FileExistsError), server.http_scheduler(Recorder(), 8):
        pass
    assert path.read_text() == "existing"


def test_two_rounds_skip_warmups_host_only_anonymous(path, monkeypatch):
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_COALESCE_ORDER", "shortest")
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(synchronize=Mock(side_effect=AssertionError)), raising=False
    )
    now = 98765432
    monkeypatch.setattr(http_trace, "monotonic", lambda: now)

    class DispatchClock(Recorder):
        runner = SimpleNamespace(last_width=8)

        def prefill(self, *args):
            nonlocal now
            now += 0.010
            return super().prefill(*args)

        def decode(self, *args):
            nonlocal now
            now += 0.003
            return super().decode(*args)

    with server.http_scheduler(DispatchClock(3), 16) as s:
        for iteration in (1, 2):
            s.incoming.put_nowait(Request([789654321] * 11, 1))
            drain(s)
            assert len(path.read_text().splitlines()) == iteration - 1
            reset(s)
            s.incoming.put_nowait(Request([789654321] * 6, 4))
            now += 0.002
            s.incoming.put_nowait(Request([789654321] * 3, 3))
            s.step()
            s.incoming.put_nowait(Request([789654321] * 7, 1))
            assert len(path.read_text().splitlines()) == iteration - 1
            drain(s)
            assert len(path.read_text().splitlines()) == iteration

    raw = path.read_text()
    assert not any(field in raw for field in ["98765432", "789654321", '"id"', '"prompt"', '"ids"'])
    for n, line in enumerate(raw.splitlines(), 1):
        info = json.loads(line)
        summary, events = info["summary"], info["events"]
        assert summary["round"] == n and summary["complete"]
        assert summary["first_eight"] == [
            {"ms": 0.0, "live": 0},
            {"ms": 2.0, "live": 0},
            {"ms": 12.0, "live": 2},
        ]
        assert summary["first_dispatch_ms"] == 2 and summary["initial_admitted"] == 2
        assert summary["prefill_host_ms"] == 20 and summary["decode_host_ms"] == 9
        assert summary["prefill_final_rows"] == 3 and summary["arrival_span_ms"] == 12
        assert events[0]["idle_start"] and events[0]["final_rows"] == 2
        assert events[0]["sizes"] == [3, 6] and events[0]["first_eight_ranks"] == [2, 1]
        assert events[1]["waiting_decode"] == 2 and not events[1]["idle_start"]
        assert events[2]["width"] == 8 and events[2]["positions"] == 16
        shape = json.dumps([(False, (3, 6)), (False, (7,))]).encode()
        assert summary["prefill_shapes_sha256"] == hashlib.sha256(shape).hexdigest()
    torch.npu.synchronize.assert_not_called()


def test_no_lookahead_count_no_extra_ordinals_or_rejected_traffic(path, monkeypatch):
    monkeypatch.setenv("QWEN_HTTP_TRACE_REQUESTS", "10")
    with server.http_scheduler(Recorder(1), 3) as s:
        reset(s)
        s.incoming.maxsize = 10
        for i in range(10):
            s.incoming.put_nowait(Request([25] * (4 if i == 0 else 1), 1))
        with pytest.raises(Full):
            s.incoming.put_nowait(Request([25] * 7, 1))
        drain(s)
    data = json.loads(path.read_text())
    summary, events = data["summary"], data["events"]
    assert summary["arrivals"] == 10 and len(summary["first_eight"]) == 8
    assert events[0]["queued"] == 9 and events[0]["final_rows"] == 0
    assert events[0]["sizes"] == [3] and events[1]["sizes"] == [1]
    assert events[1]["final_rows"] == 1
    assert events[8]["first_eight_ranks"] == [8]
    assert events[-1]["first_eight_ranks"] == [None]


def test_canceled_pre_admission_is_incomplete(path, monkeypatch):
    monkeypatch.setenv("QWEN_HTTP_TRACE_REQUESTS", "1")
    with server.http_scheduler(Recorder(1), 3) as s:
        reset(s)
        job = Request([9], 1)
        job.cancel.set()
        s.incoming.put_nowait(job)
        drain(s)
    data = json.loads(path.read_text())
    assert not data["summary"]["complete"] and not data["events"]


@pytest.mark.parametrize("enabled", [True, False])
def test_refill_action_is_observed_once_per_step(path, monkeypatch, enabled):
    for key in ("QWEN_PACKED_PREFILL", "QWEN_PREFILL_BALANCE"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("QWEN_HTTP_TRACE_REQUESTS", "4")
    monkeypatch.setenv("QWEN_PREFILL_REFILL", "2" if enabled else "0")
    monkeypatch.setenv("QWEN_PREFILL_PAIR", "1" if enabled else "0")
    recorder = Recorder(4)
    recorder.runner = SimpleNamespace(last_width=1)
    with server.http_scheduler(recorder, 12) as s:
        reset(s)
        s.incoming.put(Request([5] * 4, 12))
        s.incoming.put(Request([6] * 3, 2))
        s.step()
        s.step()
        s.incoming.put(Request([7] * 7, 3))
        s.step()
        s.incoming.put(Request([8] * 9, 8))
        drain(s)
    summary = json.loads(path.read_text())["summary"]
    assert summary["complete"]
    assert summary["refill_decodes"] == int(enabled)
    assert summary["pair_reorders"] == int(enabled)


def test_traced_width_selection_uses_live_remaining_limits(path, monkeypatch):
    monkeypatch.setenv("QWEN_HTTP_TRACE_REQUESTS", "1")

    class Streak(Recorder):
        def decode(self, rows):
            self.remaining.append(self.runner.decode_budget.copy())
            return super().decode(rows)

    base = Streak(1)
    base.model.lookup_streak = 7
    base.runner = SimpleNamespace(last_width=8, decode_budget=None)
    base.remaining = []
    with server.http_scheduler(base, 8) as s:
        reset(s)
        s.incoming.put_nowait(Request([4, 5, 6], 4, True))
        drain(s)
    assert base.remaining == [{0: 3}, {0: 2}, {0: 1}]
    assert base.runner.decode_budget is None
    assert json.loads(path.read_text())["summary"]["complete"]


def test_real_paged_mtp_dispatch_preserves_all_packets(path, tmp_path):
    model = Model(
        tiny(tmp_path, mtp=True),
        slots=2,
        max_length=64,
        draft=3,
        mtp_prefill_kv=True,
        kv_tokens=256,
    )

    def issue(s):
        jobs = [Request([3, 5, 8] * length, 8, True) for length in (1, 2, 3)]
        for job in jobs:
            s.incoming.put_nowait(job)
        drain(s)
        assert not s.pool.owned
        return [list(job.events.queue) for job in jobs]

    expected = issue(Scheduler(Dispatch(Runner(model)), 7))
    with server.http_scheduler(Dispatch(Runner(model)), 7) as s:
        reset(s)
        assert issue(s) == expected
    data = json.loads(path.read_text())
    assert data["summary"]["complete"]
    assert {e["width"] for e in data["events"] if e["phase"] == "decode"} == {4}

import pytest

from qwen_engine.scheduler import Request, Scheduler
from tests.coalesce_ab import trial
from tests.s4pack_ab import Drive, compare, score_and_keep
from tests.s4pack_replay import env, recover, settings
from tests.test_burst import Recorder


def test_score_preserves_comparison_ids(monkeypatch):
    def consume(rows, tokenizer, result, reference):
        result[1][0].pop("ids")
        return ["digest"], {"matching_requests": 1}

    monkeypatch.setattr("tests.s4pack_ab.report", consume)
    samples = [{"id": 1, "ids": [1, 2, 3], "finish": "length"}]
    saved, _, _ = score_and_keep([], None, (1, samples, {}), None)
    assert "ids" not in samples[0]
    assert saved[0]["ids"] == [1, 2, 3]
    other = [dict(saved[0], ids=[1, 2, 4])]
    assert compare(saved, other)["first_changed_position"] == 2


def setup(monkeypatch, mode="both"):
    for key, val in {**env(), **settings(mode), "QWEN_DECODE_BURST": "0"}.items():
        monkeypatch.setenv(key, val)
    s = Scheduler(Recorder(4), 12)
    a, b = Request([5] * 4, 20), Request([6] * 3, 2)
    s.incoming.put(a)
    s.incoming.put(b)
    s.step()
    s.step()
    assert s.live == {0: a} and b.generated == 2
    return s, a


def test_real_decode_wait_budget(monkeypatch):
    s, a = setup(monkeypatch)
    c = Request([4] * 5, 8)
    s.incoming.put(c)
    s.step()
    assert c.offset == 0 and a.generated == 3
    s.step()
    assert c.offset == 0 and a.generated == 4
    s.step()
    assert c.offset == 5 and a.generated == 5
    assert s.dispatch.events[-2:] == [("p", [1]), ("d", [0])]


def test_join_and_capacity(monkeypatch):
    s, _ = setup(monkeypatch)
    c, d = Request([4] * 5, 8), Request([5] * 6, 8)
    s.incoming.put(c)
    s.step()
    s.incoming.put(d)
    s.step()
    assert [c.offset, d.offset] == [5, 6]
    assert s.dispatch.events[-2:] == [("p", [1, 2]), ("d", [0])]


@pytest.mark.parametrize("reason", ["default", "deferred", "partial", "idle", "large", "full"])
def test_no_unproductive_delay(monkeypatch, reason):
    s, a = setup(monkeypatch, "control" if reason == "default" else "both")
    if reason == "idle":
        a.cancel.set()
    c = Request([7] * (10 if reason == "large" else 5), 4)
    s.incoming.put(c)
    if reason == "full":
        s.incoming.put(Request([8] * 2, 8))
        s.incoming.put(Request([8], 8))
    if reason == "partial":
        c.offset = 1
    if reason == "deferred":
        s.live[1] = c
        s.deferred = Request([8] * 12, 8)
        assert s._refill([1], {1: 5}, [0]) == [1]
    else:
        s.step()
        assert c.generated == 1


def test_pair_cannot_starve_head(monkeypatch):
    s, _ = setup(monkeypatch)
    head = Request([4] * 7, 3)
    follower = Request([2] * 9, 12)
    for j in (head, follower):
        s.incoming.put(j)
    s.step()
    assert follower.generated == 1 and head.offset == 0
    s.incoming.put(Request([8] * 10, 30))
    s.step()
    assert head.generated == 1


def test_equal_and_mergeable_pairs_remain_fifo(monkeypatch):
    s, _ = setup(monkeypatch)
    for n, limit in [(6, 9), (5, 30)]:
        s.incoming.put(Request([5] * n, limit))
    s.step()
    assert s.dispatch.events[-2] == ("p", [1, 2])
    assert not s.protected_head


@pytest.mark.parametrize("hold,pair,balance", [("3", "1", "1"), ("0", "2", "1"), ("1", "0", "0")])
def test_invalid(monkeypatch, hold, pair, balance):
    monkeypatch.setenv("QWEN_PREFILL_REFILL", hold)
    monkeypatch.setenv("QWEN_PREFILL_PAIR", pair)
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", balance)
    with pytest.raises(ValueError):
        Scheduler(Recorder(), 12)


def test_recovery_rejects_unmatched_rows():
    trace = {
        "summary": {"complete": True},
        "events": [
            {
                "phase": "prefill",
                "sizes": [4],
                "final_rows": 1,
                "batch": 1,
                "start_ms": 0,
                "host_ms": 1,
                "first_eight_ranks": [1],
            },
            {"phase": "decode", "batch": 2, "waiting_decode": 0, "start_ms": 1, "host_ms": 3},
        ],
    }
    result = {"samples": [{"ttft_ms": 1, "last_ms": 4, "output_tokens": 3}]}
    with pytest.raises(ValueError, match="Recovered work"):
        recover([(4, 16)], trace, result)


@pytest.mark.parametrize("lag", [0, 1])
def test_device_driver_on_cpu(monkeypatch, lag):
    for k, v in {**env(), **settings("both")}.items():
        monkeypatch.setenv(k, v)
    d = Recorder(8)
    d.model.max_length = 128
    rows = [
        {"id": i, "prompt": [1] * (4 + i), "max_tokens": 2 + (i % 4), "ignore_eos": True}
        for i in range(24)
    ]
    flow = {"order": list(reversed(range(8))) + list(range(8, 24)), "arrivals_ms": [0] * 8}
    drv = Drive(flow, lag)
    wall, samples, stats = trial(d, rows, 128, "original", 0, 1, drv)
    # The synthetic CPU loop can complete within one monotonic clock tick.
    assert wall >= 0 and [s["id"] for s in samples] == list(range(24))
    assert all(len(s["ids"]) == r["max_tokens"] for s, r in zip(samples, rows, strict=True))
    assert drv.extra["active_rows"] == sum(r["max_tokens"] - 1 for r in rows)
    assert drv.extra["decode_calls"] == sum(stats["decode_calls_by_batch"].values())
    assert compare(samples, samples) == {"first_changed_position": None, "different_finish": 0}
    with pytest.raises(ValueError):
        Drive({**flow, "order": list(range(23))}, lag)

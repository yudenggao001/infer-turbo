"""Count early decode dispatches, independently of tokens per verification packet."""

import pytest

from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Request, Scheduler
from tests.test_burst import Recorder
from tests.test_first_decode import Trace
from tests.tiny import tiny


def config(monkeypatch, burst, rounds, *, slots=4, chunk=10):
    for name, value in {
        "QWEN_PACKED_PREFILL": 1,
        "QWEN_PREFILL_BALANCE": 1,
        "QWEN_DECODE_FIRST_MIN_TOKENS": 1,
        "QWEN_DECODE_FIRST_ROUNDS": rounds,
        "QWEN_DECODE_BURST": burst,
    }.items():
        monkeypatch.setenv(name, str(value))
    return Scheduler(Recorder(slots), chunk)


def test_one_burst_then_second_decode_before_prefill(monkeypatch):
    s = config(monkeypatch, 1, 2)
    for n in (6, 7, 8):
        s.incoming.put(Request([3] * n, 8))
    for _ in range(3):
        s.step()
    assert s.dispatch.events == [("p", [0]), ("d", [0]), ("d", [0]), ("p", [1])]
    assert s.decode_rounds == [2, 0, 0, 0]
    assert s.first_decode_swaps == 1
    s.step()
    assert s.dispatch.events[-1] == ("d", [0, 1])


@pytest.mark.parametrize("rounds,before", [(1, False), (2, False), (3, True)])
def test_three_packets_count_calls_instead_of_tokens(monkeypatch, rounds, before):
    s = config(monkeypatch, 2, rounds)
    first, later = Request([7] * 8, 50), Request([9] * 12, 50)
    s.incoming.put(first)
    s.incoming.put(later)
    s.stop_ids = {99}
    decode = s.dispatch.decode
    packets = iter([[2] * 7, [3] * 5, [4, 99, 5, 6]])

    def packet(rows):
        decode(rows)
        return [next(packets)]

    s.dispatch.decode = packet
    for _ in range(4):
        s.step()
    pair = [("d", [0]), ("p", [1])]
    assert s.dispatch.events[-2:] == (pair if before else pair[::-1])
    assert first.generated == 15 and later.offset > 0
    assert s.decode_rounds[0] == 0 and first not in s.live.values()
    assert list(first.events.queue)[-1] == ([4, 99], "stop")


def test_first_swap_does_not_reuse_slots_and_cancellation(monkeypatch):
    s = config(monkeypatch, 0, 2, slots=3)
    a, b, c, d = [Request([3] * 6, 2) for _ in range(4)]
    for j in (a, b, c, d):
        s.incoming.put(j)
    s.step()
    b.cancel.set()
    s.step()
    assert a.generated == 2 and b.generated == 0 and c.generated == 1
    assert list(s.live) == [2, 1] and s.live[1] is d and not d.generated
    assert s.decode_rounds[0] == s.decode_rounds[1] == 0
    assert s.dispatch.events[-1] == ("p", [2])
    s.step()
    assert not c.events.empty() and d.generated == 1


def test_fixed_length_no_swap(monkeypatch):
    s = config(monkeypatch, 0, 8)
    for n in (9, 6, 7):
        s.incoming.put(Request([7] * n, 3, ignore_eos=True))
    s.step()
    s.step()
    assert s.first_decode_swaps == 0


@pytest.mark.parametrize("rounds", [0, -1])
def test_positive_round_count(monkeypatch, rounds):
    with pytest.raises(ValueError, match="QWEN_DECODE_FIRST_ROUNDS"):
        config(monkeypatch, 1, rounds)


@pytest.mark.parametrize("rounds,swaps", [(None, 1), (1, 1), (2, 2), (3, 3)])
def test_default_and_bounded_priority(monkeypatch, rounds, swaps):
    # An oversized waiting prompt must still advance once per scheduling turn.
    monkeypatch.setenv("QWEN_DECODE_FIRST_MIN_TOKENS", "1")
    monkeypatch.setenv("QWEN_DECODE_BURST", "0")
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "0")
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", "0")
    if rounds is None:
        monkeypatch.delenv("QWEN_DECODE_FIRST_ROUNDS", raising=False)
    else:
        monkeypatch.setenv("QWEN_DECODE_FIRST_ROUNDS", str(rounds))
    s = Scheduler(Recorder(), 10)
    s.incoming.put(Request([7], 32))
    s.step()
    later = Request([8] * 59, 6)
    s.incoming.put(later)
    for i in range(4):
        s.step()
        pair = [("d", [0]), ("p", [1])]
        assert s.dispatch.events[-2:] == (pair if i < swaps else pair[::-1])
        assert later.offset == (i + 1) * 10
    assert s.first_decode_swaps == swaps


@pytest.mark.parametrize("draft", [0, 7])
def test_pooled_packet_parity(monkeypatch, tmp_path, draft):
    path = tiny(tmp_path, mtp=True, quant=True)
    model = Model(path, slots=4, max_length=320, kv_tokens=1536, draft=draft, mtp_prefill_kv=True)

    def run(rounds):
        monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
        monkeypatch.setenv("QWEN_PREFILL_BALANCE", "1")
        monkeypatch.setenv("QWEN_DECODE_BURST", "1")
        monkeypatch.setenv("QWEN_DECODE_FIRST_MIN_TOKENS", "1")
        monkeypatch.setenv("QWEN_DECODE_FIRST_ROUNDS", str(rounds))
        trace = Trace(Runner(model))
        s = Scheduler(trace, 128)
        jobs = [
            Request([(3 + i + j) % 104 for j in range(n)], 6)
            for i, n in enumerate([43, 43, 84, 80, 191, 80, 200])
        ]
        for job in jobs:
            s.incoming.put(job)
        for _ in range(80):
            s.step()
            if not s.live and s.incoming.empty() and not s.deferred:
                break
        assert not s.live and not s.pool.owned and not s.deferred
        assert not any(s.decode_rounds)
        by_kind = [[call for call in trace.calls if call[0] == kind] for kind in ("p", "d")]
        return by_kind, [list(job.events.queue) for job in jobs]

    assert run(1) == run(2)

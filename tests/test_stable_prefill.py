"""Verify fixed long-prompt boundaries independently of admission order and slot reuse."""

import pytest
import torch

from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests.test_burst import Recorder
from tests.tiny import tiny


class Trace(Recorder):
    def __init__(self):
        super().__init__(4)
        self.calls = []

    def prefill(self, rows, starts, ids, more):
        self.calls.append((starts, ids, more))
        return super().prefill(rows, starts, ids, more)


@pytest.mark.parametrize("tile", [-128, 17, 640])
def test_invalid_tile(monkeypatch, tile):
    monkeypatch.setenv("QWEN_PREFILL_FIXED_TILE", str(tile))
    with pytest.raises(ValueError, match="QWEN_PREFILL_FIXED_TILE"):
        Scheduler(Recorder(), 512)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("QWEN_PREFILL_FIXED_TILE", raising=False)
    s = Scheduler(Trace(), 512)
    for _ in range(4):
        s.incoming.put(Request([3] * 512, 4))
    s.step()
    assert len(s.dispatch.calls[0][1]) == 4
    assert all(job.offset == 128 for job in s.live.values())


@pytest.mark.parametrize("packed,balance", [(0, 0), (1, 0), (1, 1)])
@pytest.mark.parametrize("burst", [0, 2])
def test_long_prompt_schedule_and_lookahead(monkeypatch, packed, balance, burst):
    monkeypatch.setenv("QWEN_PREFILL_FIXED_TILE", "256")
    monkeypatch.setenv("QWEN_PACKED_PREFILL", str(packed))
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", str(balance))
    monkeypatch.setenv("QWEN_DECODE_BURST", str(burst))
    for order, stride in (([0, 1, 2, 3], 0), ([3, 1, 2, 0], 1), ([2, 3, 0, 1], 3)):
        s = Scheduler(Trace(), 512)
        jobs = [Request([i + 3] * n, 5) for i, n in enumerate([31, 513, 256, 11])]
        for turn in range(40):
            for pos, idx in enumerate(order):
                if pos * stride == turn:
                    s.incoming.put(jobs[idx])
            s.step()
        assert not s.live and all(job.generated == 5 for job in jobs)
        for j in (1, 2):
            trace = []
            for starts, ids, more in s.dispatch.calls:
                if j + 3 in (seq[0] for seq in ids):
                    assert len(ids) == 1
                    trace.append((starts[0], len(ids[0]), more))
            expected = [(0, 257, True), (256, 257, True), (512, 1, False)]
            assert trace == (expected if j == 1 else [(0, 256, False)])


def test_short_prefix_can_pack_but_cannot_bypass_long_request(monkeypatch):
    monkeypatch.setenv("QWEN_PREFILL_FIXED_TILE", "256")
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_PREFILL_BALANCE", "1")
    s = Scheduler(Trace(), 512)
    for n in [11, 19, 427, 9]:
        s.incoming.put(Request([5] * n, 3))
    s.step()
    assert [len(p) for p in s.dispatch.calls[0][1]] == [11, 19]
    s.step()
    assert s.live[2].offset == 256 and s.live[3].offset == 0
    s.live[2].cancel.set()
    s.step()
    assert s.live[3].generated == 1 and 2 not in s.live


def compare_arrivals(path):
    """Drive the real rank-zero scheduler twice, retaining old pages between runs."""
    model = Model(
        path,
        slots=3,
        max_length=512,
        kv_tokens=1920,
        draft=5,
        mtp_steps=2,
        mtp_prefill_kv=True,
        ssm_dtype=torch.bfloat16,
    )
    dispatch = Dispatch(Runner(model))
    if model.rank:
        return dispatch.follow()

    def run(order, stride):
        s = Scheduler(dispatch, 512)
        assert s.fixed_tile == 256
        jobs = [
            Request([(7 * j + i) % 121 + 3 for i in range(n)], 5, True)
            for j, n in enumerate([257, 387, 456, 256, 53])
        ]
        for turn in range(40):
            for pos, idx in enumerate(order):
                if pos * stride == turn:
                    s.incoming.put(jobs[idx])
            s.step()
        assert not s.live and not s.pool.owned
        outputs = []
        for job in jobs:
            tokens = []
            while not job.events.empty():
                packet, reason = job.events.get_nowait()
                tokens.extend(packet)
            assert len(tokens) == job.limit and reason == "length"
            outputs.append(tokens)
        return outputs

    try:
        assert run([0, 1, 2, 3, 4], 0) == run([3, 4, 0, 2, 1], 2)
    finally:
        dispatch.stop()


def test_arrival_invariant_bf16_state_and_mtp(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_PREFILL_FIXED_TILE", "256")
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    compare_arrivals(tiny(tmp_path, mtp=True, quant=True))

"""Unequal prompt lengths, shifted MTP inputs, and TP prefill metadata."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests.profile_ascend import summarize
from tests.tiny import tiny


@pytest.mark.parametrize("draft", [0, 5])
@pytest.mark.parametrize("pooled", [False, True])
def test_packed_matches_individual_prompts(tmp_path, draft, pooled):
    path = tiny(tmp_path, mtp=True, quant=pooled)

    def create():
        m = Model(
            path,
            slots=4,
            max_length=232,
            kv_tokens=1024 if pooled else None,
            draft=draft,
            mtp_prefill_kv=True,
        )
        if pooled:
            m.layout.blocks.copy_(torch.tensor([[6, 2], [0, 5], [7, 4], [3, 1]]))
        for attn in [m.layers[1].attn] + ([m.predictor.attn] if draft else []):
            attn.k.zero_()
            attn.v.zero_()
        return Runner(m)

    ref, actual = create(), create()
    rows, starts, sizes = [3, 1, 2, 0], [0, 126, 3, 0], [118, 9, 1, 136]
    # Sum exceeds a single slot's capacity. Include a one-token tail, a
    # partially filled page, fragmented continuations, and new requests.
    prompts = torch.arange(4 * 140).view(4, 140) % 121 + 3
    tails, expected = [], []
    for seq, row, start, n in zip(prompts, rows, starts, sizes, strict=True):
        if start:
            for runner in (ref, actual):
                runner.prefill([row], seq[None, :start], [0], seq[None, start : start + 1])
        ids = seq[start : start + n]
        expected.extend(ref.prefill([row], ids[None], [start]))
        tails.append(ids.tolist())
    assert Dispatch(actual).prefill(rows, starts, tails, False) == expected
    assert actual.positions == ref.positions
    torch.testing.assert_close(actual.pending, ref.pending)
    for pair in [(actual.model.layers[1].attn, ref.model.layers[1].attn)] + (
        [(actual.model.predictor.attn, ref.model.predictor.attn)] if draft else []
    ):
        torch.testing.assert_close(pair[0].k, pair[1].k)
        torch.testing.assert_close(pair[0].v, pair[1].v)
    for _ in range(4):
        assert actual.decode(rows) == ref.decode(rows)
        torch.testing.assert_close(actual.pending, ref.pending)


@pytest.mark.parametrize("draft", [0, 5])
def test_scheduler_packs_one_wave(tmp_path, monkeypatch, draft):
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    m = Model(tiny(tmp_path, mtp=True), slots=8, max_length=64, draft=draft, mtp_prefill_kv=True)
    runner = Runner(m)
    runner.prefill = Mock(wraps=runner.prefill)
    scheduler = Scheduler(Dispatch(runner), chunk=128)
    sizes = [12, 9, 14, 11, 1, 8, 7, 8]
    jobs = [Request([3 + row] * n, 3, True) for row, n in enumerate(sizes)]
    for job in jobs:
        scheduler.incoming.put(job)
    scheduler.step()
    runner.prefill.assert_called_once()
    args, kwargs = runner.prefill.call_args
    assert args[1].shape == (1, sum(sizes)) and kwargs["lengths"] == sizes
    assert [job.offset for job in jobs] == sizes
    assert all(job.generated == 1 for job in jobs)
    while scheduler.live:
        scheduler.step()
    assert all(job.generated == 3 for job in jobs)
    event = {"phase": "prefill", "dispatch_ms": 2, "lengths": sizes}
    assert summarize([event], draft)["prefill"]["prompt_tokens"] == sum(sizes)


def test_dispatch_broadcasts_real_rows_and_lengths(monkeypatch):
    model = SimpleNamespace(device="cpu", tp=2, layout=SimpleNamespace(slots=4))
    leader, follower = Dispatch(Mock(model=model)), Dispatch(Mock(model=model))
    messages = []
    monkeypatch.setattr(torch.distributed, "broadcast", lambda t, src: messages.append(t.clone()))
    leader.prefill([2, 0], [17, 5], [[6], [7, 8, 9]], False)
    leader.prefill([3], [6], [[21, 12, 13]], True)
    leader.stop()
    monkeypatch.setattr(torch.distributed, "broadcast", lambda t, src: t.copy_(messages.pop(0)))
    follower.follow()
    assert not messages
    packed, rectangular = follower.runner.prefill.call_args_list
    assert packed.args[0] == [2, 0] and packed.args[2] == [17, 5]
    assert packed.args[1].tolist() == [[6, 7, 8, 9]] and packed.kwargs["lengths"] == [1, 3]
    assert rectangular.args[1].tolist() == [[21, 12]] and rectangular.args[3].tolist() == [[13]]


def test_big_request_makes_progress_with_short_arrivals(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    model = Model(tiny(tmp_path), slots=3, max_length=64)
    sched = Scheduler(Dispatch(Runner(model)), chunk=12)
    long = Request([4] * 36, 2, True)
    sched.incoming.put(long)
    for _ in range(2):
        for n in [8, 3]:
            sched.incoming.put(Request([5] * n, 1, True))
        sched.step()
    assert 0 < long.offset <= 12

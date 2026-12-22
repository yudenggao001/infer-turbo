"""Request-local suffix proposals and exact greedy verification."""

import pytest
import torch

from qwen_engine.lookup import Lookup, continuation
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from tests.ascend_parity import forced_top1, verify_path
from tests.tiny import tiny


def test_long_probe_and_fallback(monkeypatch):
    shared = "abcdefghijklmnop"
    anchor = "".join(map(chr, range(1000, 1080))) + shared
    query = anchor + "1ab" + shared + "2cd" + anchor
    assert continuation(query, 3) == list(map(ord, "2cd"))
    assert continuation(query, 3, 96) == list(map(ord, "1ab"))
    assert continuation(query, 3, 97) == list(map(ord, "2cd"))
    assert continuation("ABC" * 35, 5, 96) == list(map(ord, "ABCAB"))
    assert continuation("A", 3, 96) == []
    monkeypatch.setenv("QWEN_LOOKUP_WINDOW", "16")
    with pytest.raises(ValueError, match="QWEN_LOOKUP_WINDOW"):
        Lookup(1, 5)
    monkeypatch.setenv("QWEN_LOOKUP_WINDOW", "96")
    lookup = Lookup(1, 5)
    lookup.prefill([0], [0], [list(map(ord, query[:-3]))])
    # The two leading MTP predictions are provisional, even on a long hit.
    lead = list(map(ord, query[-2:]))
    token = ord(query[-3])
    assert lookup.propose([0], [[token]], [1], [lead]) == [[token, *lead, *map(ord, "1ab")]]
    assert lookup.prefix == [query[:-2]]
    lookup.prefill([0], [0], [[42]])
    assert lookup.propose([0], [[15]], [1]) == [[15, 0, 0, 0, 0, 0]]
    assert lookup.lengths == [0]


def test_anchor_backoff(monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP_ANCHOR", "5")
    lookup = Lookup(3, 6)
    prefix = list(range(13)) + [20, 21, 0, 1, 2]
    lookup.prefill([0, 1, 2], [0, 0, 0], [prefix] * 3)
    lead = [[4, 5, 19], [4, 5, 6], [28, 5, 6]]
    out = lookup.propose([0, 1, 2], [[3], [3], [3]], [1, 1, 1], lead)
    assert lookup.leads == [2, 3, 3]
    assert out[0] == out[1] == list(range(3, 10))
    assert out[2][:4] == [3, 28, 5, 6]
    assert lead[0] == [4, 5, 19]
    assert all(list(map(ord, p)) == prefix + [3] for p in lookup.prefix)
    lookup.prefill([1], [0], [[45]])
    assert lookup.leads == [2, 0, 3]


def test_longest_then_recent():
    assert continuation("123", 16) == []
    assert continuation("AAAA", 16) == [ord("A")] * 16
    assert continuation("ABCA", 7) == list(map(ord, "BCABCAB"))
    assert continuation("ABABAB", 7) == list(map(ord, "ABABABA"))
    assert continuation("abcdefghijklmnoPQbcdefghijklmnoXYabcdefghijklmno", 2) == list(
        map(ord, "PQ")
    )
    assert continuation("ABCxyzBC123ABC", 2) == list(map(ord, "xy"))
    assert continuation("ABCxyzABC123ABC", 3) == list(map(ord, "123"))
    lookup = Lookup(2, 16)
    lookup.prefill([1, 0], [0, 0], [[0, 248319, 22, 0], [0]])
    packets = lookup.propose([0, 1], [[248319], [248319, 77]], [1, 1])
    assert packets[1][:4] == [248319, 22, 0, 248319]
    assert lookup.lengths == [0, 16]
    assert 77 not in packets[1]


def test_no_padding_tokens_accepted(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_LOOKUP", "1")
    m = Model(tiny(tmp_path), slots=2, max_length=64, draft=16)
    assert not hasattr(m, "predictor") and m.draft_head is None
    m.top1 = lambda h: torch.zeros(h.shape[:2], dtype=torch.long)
    run = Runner(m)
    run.prefill([1, 0], torch.tensor([[0, 0, 0], [5, 6, 7]]), [0, 0])
    assert run.lookup.lengths == [0, 16]
    # Every padded token numerically matches the target. Neither target position
    # nor GDN page index may advance for artificial matches.
    assert run.decode([1, 0]) == [[0] * 17, [0]]
    assert run.positions == [4, 20] and run.counts == [1, 17]
    assert run.decode([0, 1]) == [[0] * 17, [0] * 17]


@pytest.mark.parametrize("mtp", [0, 2])
@pytest.mark.parametrize("quant", [True, False])
def test_verification_crosses_pages(tmp_path, quant, mtp):
    path = tiny(tmp_path, quant=quant, mtp=bool(mtp))
    plain = Runner(Model(path, slots=2, max_length=220))
    model = Model(
        path, slots=2, max_length=220, draft=16, lookup=not mtp, mtp_steps=mtp, kv_tokens=512
    )
    model.layout.blocks.copy_(torch.tensor([[2, 0], [1, 3]], dtype=torch.int32))
    spec = Runner(model)
    prompt = torch.arange(248).reshape(2, 124) % 32 + 3
    rows = [1, 0]
    truth = plain.prefill(rows, prompt, [0, 0])
    for _ in range(39):
        for seq, tokens in zip(truth, plain.decode(rows), strict=True):
            seq.extend(tokens)
    assert spec.prefill(rows, prompt[:, :120], [0, 0], prompt[:, 120:121]) is None
    assert len(spec.lookup.prefix[0]) == 120
    result = spec.prefill(rows, prompt[:, 120:], [120, 120])
    # Inject controlled packets to force full acceptance and rejection in
    # the same step, then leave all subsequent proposals to the lookup.
    spec.pending[1, 1:] = torch.tensor(truth[0][1:17])
    spec.pending[0, 1] = (truth[1][1] + 1) % 128
    spec.lookup.lengths[:] = [16, 16]
    while min(map(len, result)) < 40:
        for seq, tokens in zip(result, spec.decode(rows), strict=True):
            seq.extend(tokens)
    assert [s[:40] for s in result] == truth
    for row, output in zip(rows, result, strict=True):
        assert len(spec.lookup.prefix[row]) == 124 + len(output)


@pytest.mark.parametrize("mtp", [0, 2])
def test_cancel_and_reuse(tmp_path, mtp):
    model = Model(
        tiny(tmp_path, mtp=bool(mtp)),
        slots=1,
        max_length=128,
        draft=8,
        lookup=not mtp,
        mtp_steps=mtp,
        kv_tokens=256,
    )
    runner = Runner(model)
    scheduler = Scheduler(Dispatch(runner), 8)
    old = Request([44, 63] * 6, 24, True)
    scheduler.incoming.put(old)
    scheduler.step()
    old.cancel.set()
    new = Request([4, 5, 4], 2, True)
    scheduler.incoming.put(new)
    scheduler.step()
    assert list(map(ord, runner.lookup.prefix[0][:-1])) == new.prompt
    scheduler.step()
    assert new.generated == 2 and not scheduler.live and not scheduler.pool.owned


@pytest.mark.parametrize("mtp", [0, 1, 2])
@pytest.mark.parametrize("quant", [True, False])
def test_ragged_prompt_chunk_lookup_isolation(tmp_path, monkeypatch, quant, mtp):
    monkeypatch.setenv("QWEN_PACKED_PREFILL", "1")
    monkeypatch.setenv("QWEN_MTP_PREFILL_KV", "1")
    monkeypatch.setenv("QWEN_MTP_INT8", "1")
    path = tiny(tmp_path, mtp=True, quant=quant)
    base = Runner(Model(path, slots=4, max_length=232))
    spec = Runner(
        Model(
            path, slots=4, max_length=232, draft=16, lookup=not mtp, mtp_steps=mtp, kv_tokens=1536
        )
    )
    spec.model.layout.blocks.copy_(torch.arange(12).view(3, 4).T)
    assert hasattr(spec.model, "predictor") == bool(mtp)
    assert (spec.model.mtp_kv is not None) == bool(mtp)
    assert Scheduler(Dispatch(spec), chunk=1024).packed
    rows, starts, sizes = [3, 1, 2, 0], [0, 126, 3, 0], [118, 9, 1, 136]
    prompts, chunks, truth = [], [], []
    for i, (row, start, n) in enumerate(zip(rows, starts, sizes, strict=True)):
        seq = torch.arange(start + n) % 7 + i * 12 + 3
        prompts.append(seq.tolist())
        if start:
            assert Dispatch(spec).prefill([row], [0], [seq[: start + 1].tolist()], True) is None
            assert list(map(ord, spec.lookup.prefix[row])) == seq[:start].tolist()
        chunks.append(seq[start:].tolist())
        truth.extend(base.prefill([row], seq[None], [0]))
    out = Dispatch(spec).prefill(rows, starts, chunks, False)
    assert out == truth
    for _ in range(18):
        for seq, tokens in zip(truth, base.decode(rows), strict=True):
            seq.extend(tokens)
    while min(map(len, out)) < 19:
        for seq, tokens in zip(out, spec.decode(rows), strict=True):
            seq.extend(tokens)
    for row, ids, emitted, ref in zip(rows, prompts, out, truth, strict=True):
        assert emitted[:19] == ref
        assert list(map(ord, spec.lookup.prefix[row])) == ids + emitted


@pytest.mark.parametrize("mtp", [0, 2])
def test_wide_packed_parity_driver(tmp_path, mtp):
    model = Model(
        tiny(tmp_path, quant=True, mtp=bool(mtp)),
        slots=8,
        max_length=180,
        draft=16,
        lookup=not mtp,
        mtp_steps=mtp,
        mtp_prefill_kv=True,
    )
    sizes = [1, 10, 27, 19, 80, 114, 125, 127]
    prompts = (torch.arange(sum(sizes)) % 37 + 3)[None]
    out, trace = verify_path(model, prompts, 3, {}, sizes)
    assert len(trace) == 3
    positions, total = forced_top1(model, prompts, out, sizes)
    assert total >= 32 and positions == [[] for _ in sizes]


def test_lookup_invalid_or_discontinuous(tmp_path):
    with pytest.raises(ValueError, match="QWEN_LOOKUP"):
        Model(tiny(tmp_path), lookup=True, draft=0)
    with pytest.raises(ValueError, match="Non-contiguous"):
        Lookup(1, 5).prefill([0], [1], [[7, 8]])

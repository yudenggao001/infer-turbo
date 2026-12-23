"""An extended DSpark packet must never commit a rejected or padded column."""

import pytest
import torch

from qwen_engine.model import Model, Runner
from tests.test_dspark import build


@pytest.mark.parametrize("capacity", [15, 31])
def test_history_width_and_slot_reuse(tmp_path, monkeypatch, capacity):
    monkeypatch.setenv("QWEN_DSPARK_CAPACITY", str(capacity))
    if capacity == 31:
        monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "1")
        monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "12")
        monkeypatch.setenv("QWEN_LOOKUP_ROW", "12")
    else:
        monkeypatch.setenv("QWEN_LOOKUP_ANCHOR", "8")
    m = build(tmp_path)
    assert m.draft == capacity and m.mtp_steps == 0 and m.dspark.width == 7
    assert m.decode_widths(2) == ((8, 32) if capacity == 31 else (16,))
    monkeypatch.delenv("QWEN_LOOKUP_EXPAND", raising=False)
    monkeypatch.delenv("QWEN_LOOKUP_DIRECT", raising=False)
    monkeypatch.delenv("QWEN_LOOKUP_ROW", raising=False)
    ref = Runner(Model(tmp_path / "target", slots=2, max_length=256))
    r = Runner(m)
    rows = [1, 0]
    for start in (1, 13):
        prompt = (torch.arange(start, start + 18).reshape(2, -1) % 127).repeat(1, 12)
        want = ref.prefill(rows, prompt, [0, 0])
        for _ in range(43):
            for seq, chunk in zip(want, ref.decode(rows), strict=True):
                seq.extend(chunk)
        actual = r.prefill(rows, prompt, [0, 0])
        if capacity == 31:
            # Force a complete acceptance on one row, a rejection on the
            # other, then narrow with the accepted states in different banks.
            r.direct_pending[1] = True
            r.pending[1, 1:] = torch.tensor(want[0][1:32])
            r.direct_pending[0] = True
            r.pending[0, 1] = (want[1][1] + 1) % 128
            parts = r.decode(rows, width=32)
            assert list(map(len, parts)) == [32, 1]
            for seq, chunk in zip(actual, parts, strict=True):
                seq.extend(chunk)
        while min(map(len, actual)) < 44:
            for seq, chunk in zip(
                actual, r.decode(rows, width=8 if capacity == 31 else None), strict=True
            ):
                seq.extend(chunk)
        assert [seq[:44] for seq in actual] == want
        for i, row in enumerate(rows):
            assert list(map(ord, r.lookup.prefix[row])) == prompt[i].tolist() + actual[i]


def test_reject_short_capacity(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_DSPARK_CAPACITY", "6")
    with pytest.raises(ValueError, match="capacity"):
        build(tmp_path)


def test_static_skip_then_miss(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_DSPARK_CAPACITY", "15")
    monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "16")
    m = build(tmp_path)
    r = Runner(m)
    prompt = torch.tensor([[4, 3, 1, 9] * 8])
    seq = r.prefill([0], prompt, [0])[0]
    # Stand in for a history hit and then a miss. The anchor belongs
    # to the just-verified prefix in both cases.
    monkeypatch.setattr(
        r.lookup, "direct", lambda rows, minimum: [[ord(r.lookup.prefix[0][-1])] + [0] * 15]
    )
    seq.extend(r.decode([0])[0])
    assert r.last_skipped and r.lookup.lengths[0] == 15
    assert r.pending[0, 0].item() == seq[-1]
    monkeypatch.setattr(r.lookup, "direct", lambda rows, minimum: None)
    seq.extend(r.decode([0])[0])
    assert not r.last_skipped
    assert list(map(ord, r.lookup.prefix[0])) == prompt[0].tolist() + seq


def test_history_is_selected_per_request():
    from qwen_engine.lookup import Lookup

    lookup = Lookup(2, 15)
    prompt = [1, 2, 3, 4] * 4
    lookup.prefill([0, 1], [0, 0], [prompt, [30, 40, 50]])
    lookup.commit([0, 1], [[1, 8], [60, 9]], [1, 1])
    assert lookup.direct([0, 1], 10) is None
    packet = lookup.propose_committed(
        [0, 1], [[1, 8], [60, 9]], [1, 1], [[91, 92], [81, 82]], prefer_history=10
    )
    assert packet[0] == prompt and packet[1][:3] == [60, 81, 82]
    assert lookup.leads == [0, 2]
    assert list(map(ord, lookup.prefix[0])) == prompt + [1]
    assert list(map(ord, lookup.prefix[1])) == [30, 40, 50, 60]


def test_bidirectional_draft_page_view(tmp_path, monkeypatch):
    from qwen_engine.attention import Batch
    from tests.test_dspark import checkpoint, tiny

    monkeypatch.setenv("QWEN_DSPARK_WINDOW", "256")
    m = Model(
        tiny(tmp_path / "m", quant=True),
        slots=2,
        max_length=768,
        dspark=checkpoint(tmp_path / "d"),
        draft=7,
        kv_tokens=1792,
    )
    m.layout.blocks[0, :5] = torch.tensor([3, 1, 7, 9, 4])
    m.layout.blocks[1, :3] = torch.tensor([2, 5, 0])
    b = Batch(m.layout, torch.ones(2, 7, dtype=torch.long), [0, 1], [509, 120])
    view = m.dspark.window.bind_block(b, b.positions[:, -1])
    assert b.lengths == [516, 127] and view.lengths == [260, 127]
    assert view.block_table.tolist() == [[3, 9, 4], [2, 5, 0]]
    assert torch.equal(b.offsets, view.offsets)
    assert torch.equal(b.positions, view.positions)
    assert view.offsets.tolist()[:7] == [9 * 128 + i for i in (125, 126, 127)] + list(
        range(512, 516)
    )
    prompt = (torch.arange(509) % 127).view(1, -1)
    r = Runner(m)
    seq = r.prefill([0], prompt, [0])[0]
    for _ in range(10):
        seq.extend(r.decode([0])[0])
    vanilla = Runner(Model(tmp_path / "m", slots=1, max_length=768))
    gold = vanilla.prefill([0], prompt, [0])[0]
    for _ in range(10):
        gold.extend(vanilla.decode([0])[0])
    assert seq[:11] == gold

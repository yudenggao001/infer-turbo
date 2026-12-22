import json
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from qwen_engine.graphs import DecodeInputs
from qwen_engine.model import Model
from tests import s1par58 as probe
from tests.tiny import tiny


def test_full_stride():
    blocks = torch.full((8, 650), -1, dtype=torch.int32)
    m = NS(draft=15, device="cpu", layout=NS(blocks=blocks, num_blocks=1152))
    probe.reserve(m, [None] * 8)
    assert torch.equal(blocks[:, :129], torch.arange(8 * 129, dtype=torch.int32).reshape(8, 129))
    assert not torch.count_nonzero(blocks[:, 129:])
    m.layout.num_blocks = 1031
    with pytest.raises(ValueError):
        probe.reserve(m, [None] * 8)


def test_keep_fast_rows_until_real_limit(monkeypatch):
    # A faster row exceeds the diagnostic cutoff by the first packet and
    # reaches the actual request limit on the second packet.
    monkeypatch.setattr(probe, "LIMIT", 7)
    monkeypatch.setattr(probe.ab, "W", 16)
    rows = [{"prompt": [102] * 7} for _ in range(8)]
    m = NS(
        device="cpu",
        graphs={},
        draft=15,
        layout=NS(blocks=torch.zeros(8, 4, dtype=torch.int32), num_blocks=8),
    )

    class Driver:
        def __init__(self, model):
            self.positions = [7] * 8
            self.counts = [1] * 8

        def prefill(self, slots, ids, starts):
            return [[4]]

        def decode(self, slots):
            out = []
            for i in slots:
                size = 4 if not i else 1
                self.positions[i] += size
                self.counts[i] = size
                out.append([4] * size)
            m.graphs["target", len(slots), 16] = NS(verification=torch.full((2, len(slots), 16), 4))
            return out

    monkeypatch.setattr(probe, "Runner", Driver)
    seq, packets, coords = probe.trace(m, rows, 5)
    assert list(map(len, seq)) == [5] * 8
    assert [len(p.slots) for p in packets] == [8, 8, 7, 7]
    assert coords[0][4][:4] == (1, 0, 3, 8)
    assert coords[1][4][:4] == (4, 0, 0, 7)


@torch.inference_mode()
def test_real_lookup_trace_and_scoring(monkeypatch, tmp_path, capsys):
    m = Model(
        tiny(tmp_path, mtp=True),
        slots=8,
        max_length=256,
        kv_tokens=3072,
        draft=15,
        mtp_steps=2,
        mtp_prefill_kv=True,
    )
    monkeypatch.setattr(probe, "LIMIT", 64)
    monkeypatch.setattr(probe.ab, "W", 16)
    monkeypatch.setattr(probe.ab.source, "reserve", probe.reserve)

    def graph(n, w):
        with patch.object(m.layout, "draft", 15 if w == 16 else 0):
            stage = DecodeInputs(m.layout, n, w, True)
            stage.build(m.layout)

        def replay(b):
            with patch.object(m.layout, "draft", 15 if w == 16 else 0):
                bound = stage.build(m.layout)
            bound.rows, bound.starts, bound.lengths = b.rows, b.starts, b.lengths
            h = m.forward(bound)
            pred = m.top1(h)
            if w == 16:
                g.verification = torch.stack((pred, bound.ids))
            return h, pred

        g = NS(inputs=stage, replay=replay, verification=None)
        return g

    bank = {n: graph(n, 16) for n in range(1, 9)}
    singles = {8: graph(8, 1)}
    m.graphs.update({("target", n, 16): g for n, g in bank.items()})
    selected = [({"prompt": [i + 3] * 64}, None) for i in range(8)]
    args = NS(tokens=9, modes=["control"], natural=["control"])
    probe.process(m, selected, singles, {"control": bank}, 5, args)
    records = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert [r["phase"] for r in records] == ["original", "paired", "natural"]
    assert records[1]["changed_from_original"] == 0 and records[2]["same_as_control"] == 8
    assert all(not r["mismatches"] and r["positions"] == 72 for r in records)

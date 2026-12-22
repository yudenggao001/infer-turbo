"""S3 paired decode and trace metadata, CPU only."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from qwen_engine.graphs import DecodeInputs
from qwen_engine.model import Model
from tests import s3par54 as probe
from tests.tiny import tiny


def fixture():
    rows = [{"prompt": [101] * n} for n in (9, 14, 5)]
    seq = [[8, 15, 17, 2], [2], [13, 14, 19, 20, 2]]
    packets = [
        probe.Packet(
            [0, 2],
            [9, 5],
            [1, 1],
            [[8, 15, 17, 2, 0, 0, 0, 0], [13, 14, 3, 1, 0, 0, 0, 0]],
            [[15, 17, 2, 1], [14, 19]],
        ),
        probe.Packet([2], [7], [2], [[19, 20, 2, 1, 0, 0, 0, 0]], [[20, 2]]),
    ]
    return rows, seq, packets


def config():
    return NS(
        tp=1,
        device="cpu",
        p2p=object(),
        fia_rows=20,
        fia_step=2,
        residual_rows={8, 16, 24, 32, 40, 48, 56, 64},
        packed_residual_rows={8, 16, 24, 32, 64},
    )


def test_rows_columns_and_variants():
    m = config()
    rows, seq, packets = fixture()
    coords = probe.mapping(rows, seq, packets)
    ref = [s.copy() for s in seq]
    ref[2][4] = 12
    ref[0][2] = 18
    stats = probe.diff(m, rows, seq, coords, seq, ref, "control")
    assert stats["mismatches"] == 2
    assert stats["positions"] == 10
    a, b = stats["first_differences"]
    assert [
        a[k] for k in ("packet", "column", "row", "target_batch", "single_batch", "prefix_tokens")
    ] == [1, 1, 0, 2, 2, 11]
    assert [
        b[k]
        for k in (
            "packet",
            "column",
            "row",
            "target_batch",
            "single_batch",
            "prefix_tokens",
            "previous_accepted",
            "packet_start",
        )
    ] == [2, 1, 2, 1, 1, 9, 2, 7]
    assert a["target_reduce"] == "packed_shard" and a["single_reduce"] == "p2p"
    assert "101" not in str(stats)
    expected = {
        "control": (2, "packed_shard"),
        "fia1": (1, "packed_shard"),
        "unpacked": (2, "shard"),
        "p2p": (2, "p2p"),
        "hccl": (2, "hccl"),
    }
    for mode, (step, kind) in expected.items():
        with probe.configure(m, mode):
            assert m.fia_step == step and probe.reducer(m, 8) == kind
        assert m.fia_step == 2 and probe.reducer(m, 8) == "packed_shard"


@pytest.mark.parametrize("field", ["slots", "starts", "counts", "proposals", "accepted"])
def test_invalid_forcing(field):
    rows, seq, packets = fixture()
    array = getattr(packets[1], field)
    if isinstance(array[0], list):
        array[0][0] = 777
    else:
        array[0] = 777
    with pytest.raises(ValueError):
        probe.mapping(rows, seq, packets)


def test_step_graph_and_variant_replay(monkeypatch):
    m = config()
    m.layout = NS(slots=8)
    rows, seq, packets = fixture()
    monkeypatch.setattr(probe.source, "reserve", lambda *args: None)
    monkeypatch.setattr(probe, "prefill", lambda *args: [[x[0]] for x in seq])

    def graph(n, wide):
        def stage(ids, slots, starts, counts):
            assert len(slots) == n
            assert list(ids.shape) == [8, 8 if wide else 1]
            if wide:
                p = packets[2 - n]
                assert ids[slots].tolist() == p.proposals
                assert (slots, starts, counts) == (p.slots, p.starts, p.counts)
                return torch.tensor([y + [0] * (8 - len(y)) for y in p.accepted])
            out = []
            for i, t in zip(slots, starts, strict=True):
                k = t - len(rows[i]["prompt"]) + 1
                assert ids[i, 0].item() == seq[i][k - 1]
                out.append([seq[i][k] + int(i == 0 and k == 1)])
            return torch.tensor(out)

        return NS(inputs=NS(stage=stage), replay=lambda z: (None, z))

    assert probe.paired(m, rows, seq, packets, {n: graph(n, True) for n in (1, 2)}) == seq
    ref = probe.teacher(m, rows, seq, {n: graph(n, False) for n in (1, 2)})
    assert ref[0][1] == 16 and ref[2] == seq[2]


@torch.inference_mode()
def test_tiny_trace_and_replay(tmp_path):
    m = Model(
        tiny(tmp_path, mtp=True),
        slots=8,
        max_length=256,
        kv_tokens=3072,
        draft=7,
        mtp_prefill_kv=True,
    )
    rows = [
        {"prompt": [i + 3] * (i + 5), "max_tokens": i + 2, "ignore_eos": False} for i in range(8)
    ]

    def graph(n, w):
        with patch.object(m.layout, "draft", 7 if w == 8 else 0):
            stage = DecodeInputs(m.layout, n, w, True)
            stage.build(m.layout)

        def replay(b):
            with patch.object(m.layout, "draft", 7 if w == 8 else 0):
                batch = stage.build(m.layout)
            batch.rows, batch.starts, batch.lengths = b.rows, b.starts, b.lengths
            h = m.forward(batch)
            pred = m.top1(h)
            if w == 8:
                g.verification = torch.stack((pred, batch.ids))
            return h, pred

        g = NS(inputs=stage, replay=replay, verification=None)
        return g

    bank = {n: graph(n, 8) for n in range(1, 9)}
    singles = {n: graph(n, 1) for n in range(1, 9)}
    m.graphs.update({("target", n, 8): g for n, g in bank.items()})
    seq, packets = probe.trace(m, rows)
    coords = probe.mapping(rows, seq, packets)
    ref = probe.teacher(m, rows, seq, singles)
    assert ref == seq
    assert probe.paired(m, rows, seq, packets, bank) == seq
    assert probe.diff(m, rows, seq, coords, seq, ref, "control")["mismatches"] == 0

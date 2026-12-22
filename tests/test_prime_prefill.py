"""Check MTP first-packet capture inputs and KV placement without an NPU."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from qwen_engine.draft_window import DraftWindow
from qwen_engine.model import Model, Runner
from qwen_engine.prime_prefill import PrimeInputs, capture_prime, configured_width
from tests.prime_ab import compare
from tests.tiny import tiny


def make(tmp_path, steps=7, quant=True):
    model = Model(
        tiny(tmp_path, mtp=True, quant=quant),
        max_length=900,
        slots=2,
        kv_tokens=2048,
        draft=steps,
        mtp_prefill_kv=True,
    )
    model.draft_window = DraftWindow(model.layout, 256)
    model.mtp_tail = True
    model.trim_history = True
    return model


def test_options(tmp_path, monkeypatch):
    m = make(tmp_path)
    assert configured_width(m) == 0
    capture_prime(m, None)
    assert not m.graphs
    for width in [-3, 1, 384, 901]:
        monkeypatch.setenv("QWEN_MTP_PREFILL_GRAPH", str(width))
        with pytest.raises(ValueError, match="MTP_PREFILL_GRAPH"):
            configured_width(m)
    monkeypatch.setenv("QWEN_MTP_PREFILL_GRAPH", "512")
    assert configured_width(m) == 512
    for obj, attr in [
        (m, "trim_history"),
        (m, "draft_window"),
        (m, "mtp_kv"),
        (m.layout, "pooled"),
        (m, "mtp_steps"),
    ]:
        with patch.object(obj, attr, None), pytest.raises(ValueError, match="MTP_PREFILL_GRAPH"):
            configured_width(m)


@pytest.mark.parametrize(
    "width,steps,quant",
    [
        (385, 7, True),
        (511, 7, True),
        (512, 7, True),
        (639, 1, False),
        (769, 5, False),
    ],
)
def test_same_fc_inputs_drafts_and_all_kv_across_remapping(tmp_path, width, steps, quant):
    m = make(tmp_path, steps, quant)
    l, attn = m.layout, m.predictor.attn
    initial = l.blocks.clone()
    p = PrimeInputs(m, width)
    p.run(m)
    assert torch.equal(initial, l.blocks)
    gen = torch.Generator().manual_seed(9175)
    for row in [1, 0, 1]:
        l.blocks.copy_(torch.randperm(l.num_blocks, generator=gen).view_as(l.blocks))
        saved = l.blocks.clone()
        h = torch.randn(1, width, m.cfg.hidden_size, generator=gen)
        shifted = torch.randint(m.cfg.vocab_size, (1, width), generator=gen)
        attn.k.fill_(-13)
        attn.v.fill_(17)
        with patch.object(m, "fc", wraps=m.fc) as fc:
            expected = m.propose(h, shifted, [row], [0], [width], prefill=True)
            calls = [c.args[0].clone() for c in fc.call_args_list]
            assert [x.size(1) for x in calls] == [128, 256] + [1] * (steps - 1)
            fc.reset_mock()
            k, v = attn.k.clone(), attn.v.clone()
            attn.k.fill_(-13)
            attn.v.fill_(17)
            p.stage(l, row, h, shifted)
            with patch.object(torch, "tensor", side_effect=AssertionError):
                actual = p.run(m)
            for c, ref in zip(fc.call_args_list, calls, strict=True):
                assert torch.equal(c.args[0], ref)
        assert torch.equal(saved, l.blocks)
        assert torch.equal(expected, actual)
        assert torch.equal(k, attn.k) and torch.equal(v, attn.v)


def test_wrong_shape_slot_or_dtype_rejected_before_staging(tmp_path):
    m = make(tmp_path)
    p = PrimeInputs(m, 512)
    table = p.table.clone()
    h = torch.randn((1, 512, 16))
    ids = torch.arange(512)[None] % 127
    for row, hidden, shifted in [
        (-1, h, ids),
        (2, h, ids),
        (0, h[:, :-1], ids),
        (0, h, ids[:, :-1]),
        (1, h.half(), ids),
        (1, h, ids.int()),
        (0, h[:, :, :-1], ids),
    ]:
        with pytest.raises(ValueError, match="graph input"):
            p.stage(m.layout, row, hidden, shifted)
        assert torch.equal(p.table, table)


def test_only_final_fresh_singleton_uses_the_matching_graph(tmp_path):
    m = make(tmp_path)
    l = m.layout
    l.blocks.copy_(torch.arange(l.num_blocks).view_as(l.blocks))
    h = torch.randn(2, 512, 16)
    ids = torch.arange(1024).view(2, 512) % 126
    graph = Mock()
    m.graphs["prime", 1, 512] = graph
    m.graphs["prime", 2, 512] = graph
    m.propose(h[:1], ids[:1], [0], [0], [512])
    m.propose(h[:1], ids[:1], [0], [0], [512], prime_only=True, prefill=True)
    m.propose(h[:1], ids[:1], [0], [32], [512], prefill=True)
    m.propose(h[:1, :-1], ids[:1, :-1], [0], [0], [511], prefill=True)
    m.propose(h, ids, [0, 1], [0, 0], [512, 512], prefill=True)
    graph.replay.assert_not_called()
    assert m.propose(h[:1], ids[:1], [1], [0], [512], prefill=True) is graph.replay.return_value
    graph.replay.assert_called_once()


def test_graph_replay_and_next_target_packet_match_after_slot_reuse(tmp_path, monkeypatch):
    fake = SimpleNamespace(
        NPUGraph=Mock,
        graph=lambda *a, **k: nullcontext(),
        synchronize=lambda: None,
        memory_allocated=lambda: 0,
    )
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setenv("QWEN_MTP_PREFILL_GRAPH", "512")
    m = make(tmp_path)
    capture_prime(m, None)
    key = ("prime", 1, 512)
    graph = m.graphs[key]
    graph.graph.replay.side_effect = lambda: graph.result.copy_(graph.inputs.run(m))
    gen = torch.Generator().manual_seed(336)
    for row in [1, 0, 1]:
        m.layout.blocks.copy_(
            torch.randperm(m.layout.num_blocks, generator=gen).view_as(m.layout.blocks)
        )
        ids = torch.randint(m.cfg.vocab_size, (1, 512), generator=gen)

        def launch(row=row, ids=ids):
            runner = Runner(m)
            first = runner.prefill([row], ids, [0])
            packet = runner.pending[row].tolist()
            second = runner.decode([row])
            return first, packet, second, runner.pending[row].tolist()

        with patch.dict(m.graphs, clear=True):
            expected = launch()
        assert launch() == expected
    assert graph.graph.replay.call_count == 3


def test_ab_checks_full_kv_and_rejected_graph_columns(tmp_path, monkeypatch):
    fake = SimpleNamespace(
        NPUGraph=Mock,
        graph=lambda *a, **k: nullcontext(),
        synchronize=lambda: None,
        memory_allocated=lambda: 0,
    )
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setenv("QWEN_MTP_PREFILL_GRAPH", "512")
    m = make(tmp_path)
    capture_prime(m, None)
    graph = m.graphs["prime", 1, 512]

    class Target:
        def replay(self, b):
            h = m.forward(b)
            self.result = (h, m.top1(h))
            return self.result

    m.graphs["target", 1, 8] = Target()
    graph.graph.replay.side_effect = lambda: graph.result.copy_(graph.inputs.run(m))
    prompts = (torch.arange(1024).view(2, 512) % 126).tolist()
    stats = compare(m, prompts, 512, 1, 1)
    assert stats["whole_mtp_cache_equal"] and stats["drafts_and_first_verification_equal"]
    assert len(stats["isolated_mtp"]["samples_ms"]["eager"]) == 2
    assert len(stats["complete_prefill"]["samples_ms"]["graph"]) == 1

    def corrupt():
        graph.result.copy_(graph.inputs.run(m))
        m.predictor.attn.k[0, 0].fill_(23)

    graph.graph.replay.side_effect = corrupt
    with pytest.raises(AssertionError, match="first MTP packet"):
        compare(m, prompts, 512, 1, 1)

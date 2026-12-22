"""The CPU reference must never read an invisible or recycled draft page."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from qwen_engine.attention import Attention
from qwen_engine.draft_window import DraftWindow
from qwen_engine.model import Runner
from qwen_engine.prime_prefill import capture_prime
from tests.test_prefill_suffix import enable
from tests.test_prime_prefill import make


@pytest.mark.parametrize("length", [255, 256, 383, 384, 511, 512, 513, 639, 640, 641])
@pytest.mark.parametrize("rollout", [False, True])
def test_reference_reads_only_visible_prefix_and_tail(length, rollout):
    table = torch.tensor([[7, 3, 5, 2, 1, 6, 0, 4]], dtype=torch.int32)
    layout = NS(block=128, steps=torch.arange(1024), blocks=table, pooled=True)
    attn = Attention.__new__(Attention)
    attn.layout = layout
    attn.kv = attn.heads = 1
    attn.k = torch.zeros(8, 128, 1, 4)
    attn.v = torch.full_like(attn.k, torch.nan)
    window = DraftWindow(layout, 256)
    b = NS(
        ids=torch.zeros(1, 1),
        sizes=None,
        block_table=table,
        rows=[0],
        starts=[length - 1],
        lengths=[length],
    )
    view = window.rollout(table, torch.tensor(b.starts), 1)[0] if rollout else None
    read = window.bind(b, None, table_view=view)
    # Mark every unreadable position, including an incomplete page and
    # aligned but unused graph columns, with NaN. Any extra read poisons y.
    pos = torch.arange(read.lengths[0])
    pages = read.block_table[0, pos // 128].long()
    attn.v[pages, pos % 128] = 1
    actual = attn.reference(torch.zeros(1, 1, 1, 4), read)
    torch.testing.assert_close(actual, torch.ones_like(actual))
    assert read.starts == [length - 1] and b.lengths == [length]


def test_recycled_pages_do_not_perturb_first_proposals_or_resume(tmp_path, monkeypatch):
    enable(monkeypatch)
    torch.npu.NPUGraph = Mock
    torch.npu.memory_allocated = lambda: 0
    monkeypatch.setenv("QWEN_MTP_PREFILL_GRAPH", "512")
    m = make(tmp_path)
    capture_prime(m, None)
    key = ("prime", 1, 512)
    graph = m.graphs[key]
    graph.graph.replay.side_effect = lambda: graph.result.copy_(graph.inputs.run(m))
    gen = torch.Generator().manual_seed(96108)
    kv = m.predictor.attn
    for row in [1, 0, 1, 1, 0]:
        pages = torch.randperm(m.layout.num_blocks, generator=gen).view_as(m.layout.blocks)
        m.layout.blocks.copy_(pages)
        ids = torch.randint(m.cfg.vocab_size, (1, 512), generator=gen)

        def launch(graphs, stale, row=row, ids=ids):
            m.graphs = graphs
            r = Runner(m)
            kv.k.fill_(stale)
            kv.v.fill_(stale)
            first = r.prefill([row], ids, [0])
            packet = r.pending[row].tolist()
            outputs = [r.decode([row]) for _ in range(3)]
            return first, packet, outputs, r.pending[row].tolist(), r.positions[row]

        expected = launch({}, 0)
        assert launch({}, torch.nan) == expected
        assert launch({key: graph}, torch.nan) == expected
        assert launch({key: graph}, 173) == expected
    assert graph.graph.replay.call_count == 10

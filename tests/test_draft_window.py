from types import SimpleNamespace

import pytest
import torch

from qwen_engine.draft_window import DraftWindow


def layout(block=128, width=12):
    return SimpleNamespace(
        steps=torch.arange(block * width), block=block, blocks=torch.empty(3, width)
    )


@pytest.mark.parametrize("window", [256, 512, 1024, 2048])
def test_window_reads_prefix_and_recent_pages_only(window):
    l = layout()
    w = DraftWindow(l, window)
    lengths = [1, 128, 255, 256, 257, 383, 384, 385, 511, 512, 513, 1151, 1281, 1536]
    cols = l.blocks.size(1)
    table = torch.arange(len(lengths) * cols, dtype=torch.int32).reshape(-1, cols).flip(1)
    starts = [n - 1 for n in lengths]
    batch = SimpleNamespace(
        block_table=table,
        starts=starts,
        ids=torch.zeros(len(starts), 1),
        lengths=lengths,
        sizes=None,
    )
    v = w.bind(batch, None)
    t = w.bind(batch, torch.tensor(starts))
    assert torch.equal(v.block_table, t.block_table)
    assert v.lengths == t.lengths
    assert table is batch.block_table and batch.lengths is lengths
    for index, n in enumerate(lengths):
        actual = v.lengths[index]
        assert min(n, window) <= actual <= min(n, window + 127)
        prev = table[index, : (n + 127) // 128].tolist()
        new = v.block_table[index, : (actual + 127) // 128].tolist()
        assert new[0] == prev[0]
        assert (n - actual) % 128 == 0
        assert new[1:] == prev[1 + (n - actual) // 128 :]
        assert new[-1] == prev[-1]


@pytest.mark.parametrize("window", [-128, 0, 128, 255, 257, 2049])
def test_window_rejects_partial_blocks(window):
    with pytest.raises(ValueError, match="QWEN_MTP_WINDOW"):
        DraftWindow(layout(), window)


@pytest.mark.parametrize("n", [1, 3, 8])
def test_window_chain_matches_eager_across_pages(n):
    w = DraftWindow(layout(), 256)
    table = torch.arange(n * 12, dtype=torch.int32).reshape(n, 12).flip(1)
    first = torch.tensor([126, 380, 1023, 127, 1024, 253, 254, 511])[:n]
    rollout = w.rollout(table, first, 7)
    for step, r in enumerate(rollout):
        assert r.is_contiguous() and r.data_ptr() % 32 == 0
        pos = first + step
        batch = SimpleNamespace(
            block_table=table,
            starts=pos.tolist(),
            ids=torch.zeros(n, 1),
            lengths=(pos + 1).tolist(),
            sizes=None,
        )
        eager = w.bind(batch, None)
        chain = w.bind(batch, None, table_view=r)
        assert chain.lengths == eager.lengths
        assert torch.equal(chain.block_table[:, : w.width], eager.block_table)

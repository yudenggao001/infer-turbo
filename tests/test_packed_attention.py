"""Packed prefill metadata and cache ownership, including unequal page tails."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from qwen_engine.attention import Batch
from qwen_engine.gdn import _mega, _prefill_groups, gdn
from qwen_engine.model import Model
from tests.test_gdn import _case
from tests.tiny import tiny


def test_paged_tnd_metadata_and_rope(tmp_path):
    model = Model(tiny(tmp_path), slots=3, max_length=240, kv_tokens=768)
    layout = model.layout
    layout.blocks.copy_(torch.tensor([[5, 2], [1, 4], [3, 0]]))
    layout.mask = torch.ones(4, 4, dtype=torch.bool).triu_(1)
    rows, starts, sizes = [2, 0, 1], [127, 12, 128], [3, 1, 2]
    ids = torch.arange(6)[None]
    batch = Batch(layout, ids, rows, starts, prefill=True, lengths=sizes)
    assert batch.offsets.tolist() == [511, 0, 1, 652, 512, 513]
    assert batch.pages.tolist() == rows
    pos = [127, 128, 129, 12, 128, 129]
    torch.testing.assert_close(batch.cos[0, :, 0], layout.cos[pos])
    torch.testing.assert_close(batch.sin[0, :, 0], layout.sin[pos])
    attn = model.layers[-1].attn
    q = torch.randn(1, 6, attn.heads, attn.d)
    npu = MagicMock()
    op = npu.npu_fused_infer_attention_score
    op.return_value = q[0], None
    with patch.dict("sys.modules", torch_npu=npu):
        torch.testing.assert_close(attn.ascend(q, batch), q)
    kwargs = op.call_args.kwargs
    assert kwargs["input_layout"] == "TND"
    assert kwargs["actual_seq_lengths"] == [3, 4, 6]
    assert kwargs["actual_seq_lengths_kv"] == [130, 13, 130]
    assert kwargs["sparse_mode"] == 3 and kwargs["atten_mask"] is layout.mask
    torch.testing.assert_close(kwargs["block_table"], layout.blocks[rows])


def test_packed_invalid_rows_fail_before_writes(tmp_path):
    layout = Model(tiny(tmp_path), slots=2, max_length=100).layout
    ids = torch.arange(3)[None]
    for rows, starts, sizes in [
        ([1, 1], [0, 0], [1, 2]),
        ([0, 1], [0, 127], [1, 2]),
        ([1, 0], [0, 0], [0, 3]),
        ([1, 0], [0, 0], [1, 1]),
    ]:
        with pytest.raises(ValueError, match="Packed prefill"):
            Batch(layout, ids, rows, starts, prefill=True, lengths=sizes)
    with pytest.raises(ValueError, match="Packed prefill"):
        Batch(layout, ids, [1, 0], [0, 0], lengths=[1, 2])


def test_packed_gdn_state_matches_independent_requests():
    sizes = [3, 129, 1, 63]
    inputs, weights, cache = _case(sum(sizes), drafts=5)
    ref = tuple(x.clone() for x in cache)
    slots = torch.tensor([3, 8, 0, 5], dtype=torch.int32)
    packed = [x[:1] for x in inputs]
    expected = [
        gdn(*block, *weights, *ref, slots[i : i + 1])
        for i, block in enumerate(zip(*(x.split(sizes, dim=1) for x in packed)))
    ]
    actual = gdn(*packed, *weights, *cache, slots, sizes=sizes)
    torch.testing.assert_close(actual, torch.cat(expected, 1))
    torch.testing.assert_close(cache, ref)


def test_mega_ragged_cu_seqlens_and_workspace():
    sizes = [1, 127, 129]
    slots = torch.tensor([3, 5, 0], dtype=torch.int32)
    inputs, weights, cache = _case(sum(sizes), nk=1, nv=2, dk=128, dv=128, dtype=torch.bfloat16)
    ops = MagicMock()
    with patch.object(torch, "npu", create=True) as npu:
        npu.current_stream.return_value.npu_stream = 0
        out = _mega(ops, *(x[:1] for x in inputs), *weights, *cache, slots, None, sizes=sizes)
    ops.mega_gdn_paged_prefill.assert_called_once()
    args, kwargs = ops.mega_gdn_paged_prefill.call_args
    torch.testing.assert_close(args[8], slots)
    torch.testing.assert_close(args[9], slots)
    assert args[11].tolist() == [0, 1, 128, 257]
    assert args[13] == (1 + 1 + 2) * 2
    assert kwargs["out"].data_ptr() == out.data_ptr()
    groups = _prefill_groups("cpu", 0, (1, 8191, 3, 8193, 4))
    assert [(seqs, rows, cu.tolist(), tiles) for seqs, rows, cu, tiles in groups] == [
        (slice(0, 2), slice(0, 8192), [0, 1, 8192], 65),
        (slice(2, 3), slice(8192, 8195), [0, 3], 1),
        (slice(3, 4), slice(8195, 16388), [0, 8193], 65),
        (slice(4, 5), slice(16388, 16392), [0, 4], 1),
    ]

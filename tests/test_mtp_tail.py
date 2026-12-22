import pytest
import torch

from qwen_engine.model import Model, Runner
from tests.tiny import tiny


def test_tail_needs_kv_projection(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    path = tiny(tmp_path, mtp=True)
    with pytest.raises(ValueError, match="QWEN_MTP_PREFILL_KV"):
        Model(path, draft=5, mtp_prefill_kv=False)
    assert not Model(path, draft=0).mtp_tail


@pytest.mark.parametrize("steps", [1, 3, 8])
def test_ragged_tail_matches_full_across_pages(tmp_path, monkeypatch, steps):
    path = tiny(tmp_path, mtp=True)
    monkeypatch.setenv("QWEN_MTP_TAIL", "0")
    base = Model(
        path, max_length=180, kv_tokens=512, slots=2, draft=8, mtp_steps=steps, mtp_prefill_kv=True
    )
    monkeypatch.setenv("QWEN_MTP_TAIL", "1")
    fast = Model(
        path, max_length=180, kv_tokens=512, slots=2, draft=8, mtp_steps=steps, mtp_prefill_kv=True
    )
    rows = [1, 0]
    prompt = torch.arange(246).view(2, 123) % 113
    for m in (base, fast):
        m.layout.blocks.copy_(torch.tensor([[1, 3], [0, 2]], dtype=torch.int32))
        Runner(m).prefill(rows, prompt, [0, 0])
    torch.manual_seed(1)
    starts = [123, 123]
    for counts in ([9, 1], [2, 5], [1, 9]):
        h = torch.randn(2, 9, base.cfg.hidden_size)
        shifted = torch.randint(0, 110, (2, 9))
        a = base.propose(h, shifted, rows, starts, counts)
        b = fast.propose(h, shifted, rows, starts, counts)
        assert a.tolist() == b.tolist()
        starts = [s + n for s, n in zip(starts, counts)]
        for key in ("k", "v"):
            for row, end in zip(rows, starts):

                def read(m, key=key, row=row, end=end):
                    cache = getattr(m.predictor.attn, key)
                    return cache[m.layout.blocks[row].long()].flatten(0, 1)[:end]

                torch.testing.assert_close(read(base), read(fast))

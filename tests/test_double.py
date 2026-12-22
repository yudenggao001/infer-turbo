"""Alternating physical GDN banks at speculative widths 8 and 32."""

import pytest
import torch

from qwen_engine.attention import Batch
from qwen_engine.model import Model
from tests.ascend_parity import switch_parity
from tests.tiny import tiny


@pytest.mark.parametrize("direct", [True, False])
def test_double_switch(tmp_path, monkeypatch, direct):
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "1")
    if direct:
        monkeypatch.setenv("QWEN_LOOKUP_DIRECT", "12")
    m = Model(
        tiny(tmp_path, mtp=True, quant=True),
        slots=2,
        draft=31,
        mtp_steps=7,
        max_length=512,
        mtp_prefill_kv=True,
    )
    switch_parity(m, torch.arange(248).view(2, 124) % 115)


@pytest.mark.parametrize("quant", [True, False])
@torch.no_grad()
def test_alternating_banks(tmp_path, monkeypatch, quant):
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "1")
    path = tiny(tmp_path, mtp=True, quant=quant)
    m = Model(
        path,
        slots=3,
        draft=31,
        mtp_steps=7,
        max_length=512,
        ssm_dtype=torch.bfloat16 if quant else torch.float32,
    )
    monkeypatch.delenv("QWEN_LOOKUP_EXPAND")
    ref = Model(path, slots=3, max_length=512, ssm_dtype=torch.bfloat16 if quant else torch.float32)
    rows = [2, 0]
    seq = torch.arange(864).view(2, -1) % 113 + 1
    for model in (m, ref):
        model.forward(Batch(model.layout, seq[:, :30], rows, [0] * 2, prefill=True))
    prev = [1, 1]
    starts = [30, 30]
    for w, counts in [
        (32, [16, 17]),
        (32, [32, 32]),
        (8, [1, 6]),
        (32, [23, 8]),
        (32, [17, 31]),
        (32, [2, 1]),
        (8, [5, 3]),
    ]:
        ids = torch.stack([x[s : s + w] for x, s in zip(seq, starts)])
        b = Batch(m.layout, ids, rows, starts, torch.tensor(prev, dtype=torch.int32))
        result = m.forward(b)
        for i in range(2):
            values = []
            for pos in range(counts[i]):
                x = ids[i : i + 1, pos : pos + 1]
                values.append(ref.forward(Batch(ref.layout, x, [rows[i]], [starts[i] + pos])))
            torch.testing.assert_close(
                result[i, : counts[i]], torch.cat(values, 1)[0], atol=2e-5, rtol=2e-5
            )
            starts[i] += counts[i]
            prev[i] = 1 + ((counts[i] - 1) ^ ((prev[i] - 1) & 16))

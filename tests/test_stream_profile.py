from types import SimpleNamespace

import pytest
import torch

from qwen_engine.model import Model, Runner
from tests.stream_profile import continuous
from tests.tiny import tiny


@pytest.mark.parametrize("burst", [0, 2])
def test_stream_replenishment_and_truncation(tmp_path, monkeypatch, burst):
    monkeypatch.setenv("QWEN_DECODE_BURST", str(burst))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    model = Model(tiny(tmp_path, mtp=True), slots=2, max_length=72, draft=3, kv_tokens=256)
    rows = [
        {"prompt": [7] * n, "max_tokens": m, "ignore_eos": True}
        for n, m in [(2, 2), (23, 12), (8, 1), (19, 5), (2, 14)]
    ]
    s = continuous(Runner(model), rows, 8, 2)
    assert s["prefill"]["tokens"] == 54
    assert s["outputs"]["all"]["emitted"] == 34
    assert s["outputs"]["up_to_8"]["requests"] == 3
    assert s["outputs"]["over_8"]["requests"] == 2
    assert sum(d["emitted"] for d in s["decode_by_batch"].values()) == 34 - 5
    for bucket in s["outputs"].values():
        assert 0 <= bucket["prefill_component_tpot_ms"] <= bucket["tpot_ms"]

"""Pace planned or packed asynchronous prefill, one record per group of layers."""

from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch

from qwen_engine import rs_prefill as rs
from qwen_engine.model import Model
from tests.tiny import tiny


@pytest.mark.parametrize("period", (-1, 1, 2, 4, 8, 12, 16, 20, 64))
def test_period_needs_wave_plan(tmp_path, monkeypatch, period):
    monkeypatch.setenv("QWEN_RS_PERIOD", str(period))
    with pytest.raises(ValueError, match="QWEN_RS_PERIOD"):
        Model(tiny(tmp_path))


@pytest.mark.parametrize("period", (0, 2, 4, 8, 12, 16, 20))
@pytest.mark.parametrize(
    "planned,async_rs",
    [
        (True, True),
        (False, True),
        (True, False),
        ("packed", True),
        ("ragged", True),
        ("ragged", False),
    ],
)
def test_pacing(monkeypatch, period, planned, async_rs):
    primary, side = MagicMock(), MagicMock()
    actions = []

    class Event:
        def record(self, stream):
            assert stream is primary
            self.boundary = layer_count[0]
            actions.append(("record", self.boundary))

        def synchronize(self):
            actions.append(("host", self.boundary))

    monkeypatch.setattr(
        torch, "npu", NS(Event=Event, current_stream=lambda: primary), raising=False
    )
    layer_count = [0]

    class Lane:
        def attention(self, layer):
            return layer

        def mlp(self, layer):
            if self is lanes[-1]:
                layer_count[0] += 1
            return layer

        def submit(self, layer, *args):
            pass

    lanes = [Lane() for _ in range(3)]
    monkeypatch.setattr(rs, "_parts", lambda *a: (1, lanes))
    monkeypatch.setattr(rs, "_join", lambda *a: "complete")
    model = NS(
        rs_stream=side,
        rs_prefill="1" if async_rs else "serial",
        rs_parallel=False,
        rs_period=period,
        rs_order="wave",
        layers=[NS(post=1, pre=1, attn=1) for _ in range(64)],
        norm=2,
    )
    batch = NS(rs_segments=lanes) if planned else NS()
    if planned == "packed":
        model.rs_period = 0
        model.rs_packed_period = period
        batch = NS(sizes=[512, 8192])
    if planned == "ragged":
        model.rs_period = 0
        model.rs_unplanned_period = period
        batch = NS()
    assert rs.forward(model, None, batch) == "complete"
    assert layer_count == [64]
    expected = []
    if planned and async_rs and period:
        for layer in range(period, 64, period):
            expected.append(("record", layer))
            if layer > period:
                expected.append(("host", layer - period))
    assert actions == expected
    assert primary.wait_stream.call_count == int(async_rs)
    assert side.wait_stream.call_count == int(async_rs)

"""CPU coverage for opt-in selection and the TP4 comparison protocol."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from qwen_engine.model import Model
from tests import mm22_ab as tool
from tests.tiny import tiny

spec = spec_from_file_location("mm22", Path(__file__).resolve().parents[1] / "kernels/mm22/mm22.py")
mm22 = module_from_spec(spec)
spec.loader.exec_module(mm22)


@pytest.mark.parametrize("middle", [0, 4])
@pytest.mark.parametrize("mode", ["0", "stream"])
def test_switches_are_independent(tmp_path, monkeypatch, middle, mode):
    # Use a CPU tiny model to check routing; never load a device extension.
    target = mm22.Target(lambda *args: "base", lambda *args: "stream")
    monkeypatch.setitem(sys.modules, "mm22", NS(prepare_target=lambda model: target))
    monkeypatch.setenv("QWEN_MM22", mode)
    monkeypatch.setenv("QWEN_LOOKUP_MID", str(middle))
    monkeypatch.setenv("QWEN_LOOKUP_MID_AFTER", "0")
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "1")
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND_BATCH", "4")
    monkeypatch.setenv("QWEN_MTP_PREFILL_KV", "1")
    m = Model(tiny(tmp_path, mtp=True, quant=True), slots=4, max_length=224, draft=31, mtp_steps=7)
    assert hasattr(m, "mm22") == (mode == "stream")
    assert m.decode_widths(1) == ((8, 16, 32) if middle else (8, 32))
    m._forward = lambda b: target(b.ids.reshape(-1, 1), None, None, None)
    for batch in range(1, 5):
        for width in m.decode_widths(batch):
            ids = torch.zeros(batch, width, dtype=torch.long)
            assert m.forward(NS(ids=ids, prefill=True)) == "base"
            expected = "stream" if mode == "stream" and ids.numel() <= 32 else "base"
            assert m.forward(NS(ids=ids, prefill=False)) == expected
            assert not target.active


def test_middle_coverage_not_confused_with_equal_row_count(monkeypatch):
    m = NS(layout=NS(capture=None), mid_min=4, decode_widths=lambda b: (8, 16, 32))
    m.mm22 = mm22.Target(original, lambda *args: None)

    def capture(model, sizes):
        for batch in sizes:
            for width in widths:
                rows = batch * width
                if rows <= 32:
                    model.layout.capture = NS(
                        b=NS(prefill=False, ids=torch.empty((batch, width))),
                        inputs=NS(target=True),
                    )
                    for n, k, _ in mm22.SHAPES.values():
                        model.mm22.kernel(torch.empty(rows, k), None, torch.empty(n), None, 2)
        model.layout.capture = None

    monkeypatch.setattr(tool, "capture", capture)
    widths = [8, 32]
    with pytest.raises(RuntimeError, match="middle-width"):
        tool.capture_checked(m, 4)
    widths.append(16)
    assert tool.capture_checked(m, 4)


def original(*args):
    return "original"


def projection(name):
    n, k, _ = mm22.SHAPES[name]
    return NS(
        weight=torch.empty((n // 128, k // 32, 128, 32), device="meta", dtype=torch.int8),
        scale=torch.empty(n, device="meta", dtype=torch.bfloat16),
        packed_mm=original,
    )


def build():
    kinds = ["linear_attention"] * 3 + ["full_attention"]
    layers = []
    for kind in kinds * 16:
        mlp = NS(out=projection("down"), gate_up=NS(packed_mm=original))
        if kind == "linear_attention":
            attn = NS(proj=projection("qkvz"), ab=NS(packed_mm=None), output=NS(packed_mm=None))
        else:
            attn = NS(qkv=projection("qkv"), o=projection("o"))
        layers.append(NS(mlp=mlp, attn=attn))
    return NS(
        layers=layers,
        device=NS(type="npu"),
        embed=NS(dtype=torch.bfloat16),
        tp=4,
        cfg=NS(q4=False, num_experts=0, hidden_size=5120, layer_types=kinds * 16),
        predictor=NS(mlp=NS(out=projection("down"))),
        head=NS(packed_mm=original),
    )


def test_target_only(monkeypatch):
    m = build()
    monkeypatch.setattr(mm22, "prepare", lambda: lambda *args: args[-1])
    op = mm22.prepare_target(m)
    assert not op.active and op.original is original
    for i, layer in enumerate(m.layers):
        assert layer.mlp.out.packed_mm is op
        assert layer.mlp.gate_up.packed_mm is original
        if i % 4 == 3:
            assert layer.attn.o.packed_mm is layer.attn.qkv.packed_mm is op
        else:
            assert layer.attn.proj.packed_mm is op
            assert layer.attn.ab.packed_mm is layer.attn.output.packed_mm is None
    assert m.predictor.mlp.out.packed_mm is m.head.packed_mm is original
    m.mm22 = op
    m._forward = lambda b: op(b.ids.reshape(-1, 1), None, None, None)
    for n in (1, 4, 8, 16, 24, 31, 32, 33, 64, 128):
        for prefill in (True, False):
            b = NS(ids=torch.zeros((1, n)), prefill=prefill)
            assert Model.forward(m, b) == (2 if n <= 32 and not prefill else "original")
            assert not op.active


def test_exception_resets_route():
    op = mm22.Target(original, lambda *args: 2)

    def fail(_):
        assert op.active
        raise RuntimeError("sentinel")

    with pytest.raises(RuntimeError, match="sentinel"):
        Model.forward(NS(mm22=op, _forward=fail), NS(prefill=False, ids=torch.zeros(3, 8)))
    assert not op.active


@pytest.mark.parametrize("setting", ["tp", "q4", "moe", "shape", "unpacked", "bf16", "kind"])
def test_rejected_before_binding(setting):
    m = build()
    if setting == "tp":
        m.tp = 2
    elif setting == "q4":
        m.cfg.q4 = True
    elif setting == "moe":
        m.cfg.num_experts = 2
    elif setting == "shape":
        m.layers[-1].attn.o = projection("qkv")
    elif setting == "unpacked":
        m.layers[-1].attn.o.packed_mm = None
    elif setting == "bf16":
        m.embed.dtype = torch.float16
    else:
        m.cfg.layer_types[-1] = "unknown"
    with pytest.raises(ValueError, match="QWEN_MM22"):
        mm22.prepare_target(m)
    assert m.layers[0].mlp.out.packed_mm is original


def test_audit_refuses_partial_matches():
    zero = torch.tensor([0.0], dtype=torch.bfloat16)
    assert tool.tensor_bytes(zero) != tool.tensor_bytes(-zero)
    cfg = {"case": "S5"}
    audit = {"trace": "a", "output": "b", "hidden": "c"}
    base = {"mode": "0", "config": cfg, "audit": audit}
    tool.compatible(base, cfg, audit)
    for key in audit:
        with pytest.raises(ValueError, match=key):
            tool.compatible(base, cfg, {**audit, key: "different"})
    with pytest.raises(ValueError):
        tool.compatible(base, {"case": "S2"}, audit)


def test_audit_counts_full_packets(monkeypatch):
    h = torch.zeros((1, 8, 5120), dtype=torch.bfloat16)
    graph = NS(result=(h, None), verification=torch.arange(16).view(2, 1, 8))
    model = NS(
        layout=NS(slots=2),
        draft=31,
        device="cpu",
        lookup=False,
        expand=False,
        graphs={("target", 1, 8): graph},
    )

    def decode(runner, rows, *, width=None):
        runner.last_width = width
        return [[10, 11] for _ in rows]

    monkeypatch.setattr(tool.Runner, "decode", decode)
    a, b = tool.AuditRunner(model), tool.AuditRunner(model)
    a.decode([0], width=8)
    b.decode([0], width=8)
    assert a.hidden.digest() == b.hidden.digest() and a.trace.digest() == b.trace.digest()
    a.decode([0], width=8)
    h[0, 7, -1] = -0.0
    graph.verification[-1, -1, -1] += 1
    b.decode([0], width=8)
    assert a.positions_checked == 16 and a.small_packets == 2
    assert a.hidden.digest() != b.hidden.digest() and a.trace.digest() != b.trace.digest()


def test_measurement_summary():
    stats = {
        "synchronized_wall_ms": 3000,
        "prefill": {"ms": 1000},
        "decode_by_batch": {1: {"calls": 3, "ms": 1000}, 2: {"calls": 2, "ms": 400}},
        "outputs": {"all": {"emitted": 600, "ttft_ms": 1200, "tpot_ms": 4.1}},
    }
    result = tool.summarize(stats)
    assert result["output_tok_s"] == 200 and result["decode_ms"] == 1400 and result["decodes"] == 5
    assert tool.summarize_pair(result, result)["throughput_ratio"] == 1

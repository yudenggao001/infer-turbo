import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch

from qwen_engine.attention import Batch
from qwen_engine.linear import swiglu
from qwen_engine.model import Model
from tests.test_p2p import _fused, _quantized, _rings
from tests.tiny import tiny


@pytest.mark.parametrize("gate18", [False, True])
@pytest.mark.parametrize("rank", range(4))
def test_packed_local_residual(tmp_path, rank, gate18):
    model = Model(tiny(tmp_path, quant=True), dtype=torch.bfloat16, slots=4, max_length=96)
    ops = MagicMock()
    ops.p2p_ar_rmsnorm.side_effect = _fused
    rings = _rings(ops)
    x = torch.randn(4, 8, 16, generator=torch.Generator().manual_seed(881)).bfloat16()
    b = Batch(model.layout, torch.ones(4, 8, dtype=torch.long), list(range(4)), [0] * 4)
    expected = rings.forward(model, x, b)
    calls = []

    def local(y):
        return y.chunk(4)[rank]

    def basis(delta, res, gamma, eps, packed):
        args = ops.p2p_ar_rmsnorm.call_args_list[len(calls)].args
        assert torch.equal(args[0], delta)
        assert torch.equal(local(args[1]), res)
        assert gamma is args[2] and eps == args[5]
        calls.append(packed)
        *values, full = (_quantized if packed else _fused)(*args)
        return (*values, local(full))

    def bind(proj, fuse):
        def mm(codes, step, dtype):
            acc = codes.float() @ proj.weight.float().t()
            return (acc * step[:, None] * proj.scale.float().flatten()).to(dtype)

        proj.from_quant = mm
        if fuse:

            def fused(q, w, s, step, formula, cores):
                assert w is proj.weight and s is proj.scale and formula == 0 and cores == 17
                return swiglu(mm(q, step, x.dtype))

            return fused

    for layer in model.layers:
        layer.mlp.decode_gate = bind(layer.mlp.gate_up, gate18)
    bind(model.layers[1].attn.qkv, False)
    model.residual_rows = {32}
    model.packed_residual_rows = {32}
    model.residual_ring = NS(local=local, call=lambda *a: basis(*a, False))
    model.packed_residual_ring = NS(call=lambda *a: basis(*a, True))
    actual = rings.forward(model, x, b)
    assert torch.equal(actual, expected)
    assert calls == [True, True, True, False]


@pytest.mark.parametrize("fault", ["none", "code", "scale", "local", "hidden"])
def test_check_quant_packet(monkeypatch, fault):
    ops = MagicMock()
    ops.p2p_ar_rmsnorm.side_effect = _fused
    rings = _rings(ops)
    norm = NS(weight=torch.ones(5120, dtype=torch.bfloat16), eps=1e-6)
    monkeypatch.setattr("qwen_engine.p2p.dist.all_reduce", lambda t: None)

    def local(r):
        return r.chunk(4)[1]

    def quant(y, dst_type):
        return y.to(dst_type), torch.ones(y.size(0))

    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu_dynamic_quant=quant))

    def trial(x, r, w, eps, audit):
        assert audit
        h, res = _fused(*ops.p2p_ar_rmsnorm.call_args.args)
        q, step = quant(h, torch.int8)
        values = {"code": q, "scale": step, "local": local(res), "hidden": local(h)}
        if fault != "none":
            values[fault].flatten()[0] += 2
        return tuple(values.values())

    args = (NS(rank=1, local=local), norm, {8}, NS(call=trial), {8})
    if fault == "none":
        rings.check_shards(*args)
    else:
        with pytest.raises(RuntimeError, match="disagrees"):
            rings.check_shards(*args)

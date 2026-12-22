"""CPU TP4 reference and dependency checks for the two-stream prefill path."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_engine.attention import Batch
from qwen_engine.model import Model
from qwen_engine.overlap import _split
from qwen_engine.rs_prefill import prepare
from qwen_engine.sequence import _gather
from qwen_engine.weights import Projection
from tests.test_prefill_quant import _from_quant, _quant
from tests.tiny import tiny


def test_requirements(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_RS_PREFILL", "1")
    with pytest.raises(ValueError, match="QWEN_RS_PREFILL"):
        Model(tiny(tmp_path))


class Stream:
    def __init__(self):
        self.waits = 0

    def wait_stream(self, other):
        assert other is not self
        self.waits += 1


class Event:
    def __init__(self):
        self.ready = False

    def record(self, stream):
        assert not self.ready
        self.ready = True
        self.stream = stream

    def wait(self, stream):
        assert self.ready and self.stream is not stream
        self.ready = False


def _quant_bf16(*args):
    _, _, r, h = _quant(*args)
    fp = h.float()
    step = fp.abs().amax(-1) / 127
    step = torch.where(step == 0, 1.0, step)
    return (fp / step[:, None]).round().clamp(-127, 127).to(torch.int8), step, r, h


def _reference(model, batch):
    """Use RS followed immediately by BF16 gather to match reduction ordering."""

    def add(x, partial):
        flat = partial.flatten(0, 1)
        pad = -len(flat) % model.tp
        padded = torch.cat((flat, flat[-1:].expand(pad, -1)))
        shard = torch.empty_like(padded.chunk(model.tp)[0])
        dist.reduce_scatter_tensor(shard, padded)
        return x + _gather(shard, model.tp)[: len(flat)].view_as(x)

    dim, _, a, b = _split(model.layout, batch)
    output = []
    for part in (a, b):
        x = model.embed[part.ids]
        for layer in model.layers:
            x = add(x, layer.attn(layer.pre(x), part))
            x = add(x, layer.mlp(layer.post(x)))
        output.append(model.norm(x))
    return torch.cat(output, dim=dim)


@torch.no_grad()
def _worker(path):
    m = Model(path, slots=4, max_length=2048, dtype=torch.bfloat16)
    m.layers.append(copy.deepcopy(m.layers[0]))
    m.overlap_threshold = 1
    m.prefill_quant, m.rs_prefill = "1", "1"
    m.prefill_ops = SimpleNamespace(
        gamma_add_rmsnorm_quant=lambda *args: _quant_bf16(*args)[:3],
        gamma_add_rmsnorm_quant_dual=_quant_bf16,
    )
    prepare(m)
    # Single request split on 128-token boundary, dense rows and uneven
    # packed halves with padding on both sides of the TP partition.
    for sizes in ([1033], [129] * 4, [273, 253, 662, 89]):
        rows = [3, 0, 2, 1][: len(sizes)]
        ids = torch.arange(sum(sizes)) % 123 + 3
        packed = len(set(sizes)) > 1
        ids = ids.view(1 if packed else len(rows), -1)
        b = Batch(
            m.layout, ids, rows, [0] * len(rows), prefill=True, lengths=sizes if packed else None
        )
        reference = _reference(m, b)
        for mode in ("serial", "1"):
            m.rs_prefill = mode
            before = m.rs_stream.waits
            y = m.forward(b)
            expected = 0 if mode == "serial" else 4 * len(m.layers) + 1
            assert m.rs_stream.waits - before == expected
            torch.testing.assert_close(y, reference, atol=0, rtol=0)


def _threaded(_, rendezvous, path):
    from torch.testing._internal.distributed import multi_threaded_pg as pg

    torch.set_num_threads(1)
    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    pg._install_threaded_pg()

    def run(rank):
        try:
            dist.init_process_group(
                "threaded",
                init_method=rendezvous,
                rank=rank,
                world_size=4,
                timeout=timedelta(seconds=60),
            )
            try:
                _worker(path)
            finally:
                dist.destroy_process_group()
        except BaseException as exc:
            pg.ProcessLocalGroup.exception_handle(exc)
            raise

    npu = SimpleNamespace(
        Stream=Stream, Event=Event, current_stream=Stream, stream=lambda s: nullcontext()
    )
    with (
        patch.object(torch, "npu", npu, create=True),
        patch.object(Projection, "from_quant", _from_quant),
        ThreadPoolExecutor(4) as pool,
    ):
        list(pool.map(run, range(4)))


def test_two_stream_tp4(tmp_path):
    path = tiny(tmp_path, quant=True)
    cfg = path / "config.json"
    config = json.loads(cfg.read_text(encoding="utf8"))
    config["text_config"].update(linear_num_key_heads=4, linear_key_head_dim=2)
    cfg.write_text(json.dumps(config), encoding="utf8")
    mp.spawn(_threaded, args=((tmp_path / "pg").as_uri(), path), nprocs=1)

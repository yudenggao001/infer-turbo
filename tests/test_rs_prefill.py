"""CPU TP4 reference and dependency checks for the two-stream prefill path."""

import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_engine.attention import Batch
from qwen_engine.model import Model
from qwen_engine.overlap import _split
from qwen_engine.rs_prefill import _schedule, _windows, prepare
from qwen_engine.sequence import _gather
from qwen_engine.weights import Projection
from tests.rs_window_ab import DEFAULT, Plan
from tests.test_prefill_quant import _from_quant, _quant
from tests.tiny import tiny


def test_requirements(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_RS_PREFILL", "1")
    with pytest.raises(ValueError, match="QWEN_RS_PREFILL"):
        Model(tiny(tmp_path))


def test_ordering_and_partition_guards():
    for count in range(2, 15, 2):
        for order in ("wave", "stagger"):
            jobs = _schedule(count, 9, order)
            assert len(jobs) == 18 * count
            for lane in range(count):
                assert [s for s, j in jobs if j == lane] == list(range(18))
            for stage in range(18):
                assert [j for s, j in jobs if s == stage] == list(range(count))
    assert _schedule(4, 4, "wave") != _schedule(4, 4, "stagger")
    for n in (1, 4):
        batch = SimpleNamespace(ids=torch.empty(n, 20480), rows=list(range(n)), sizes=None)
        parts = _windows(batch, 16384)
        assert parts[0] == (0, 16384 // n)
        assert parts[-1][1] == 20480
        assert sum(b - a for a, b in parts) == 20480
        batch.sizes = [20480] * n
        assert _windows(batch, 16384) == [(0, 20480)]
    batch = SimpleNamespace(ids=torch.empty(1, 16393), rows=[3], sizes=None)
    assert _windows(batch, 16384) == [(0, 16393)]


@pytest.mark.parametrize("n", [1, 4])
def test_screen_plans(n):
    ids = torch.empty((n, 20480))
    modes = [Plan.parse(text, ids, 4096) for text in DEFAULT[n]]
    for p in modes:
        for spans in (p.calls, p.reference):
            assert spans[0][0] == 0 and spans[-1][1] == 20480
            assert all(a[1] == b[0] for a, b in pairwise(spans))
    assert modes[1].reference == modes[2].reference == modes[0].reference
    assert modes[1].calls == modes[2].calls != modes[0].calls
    assert modes[1].order == "wave" and modes[2].order == "stagger"
    assert Plan.parse(DEFAULT[n][1] + ":g", ids, 4096).gate
    assert Plan.parse(DEFAULT[n][1] + ":p", ids, 4096).parallel
    assert Plan.parse(DEFAULT[n][1] + ":pg", ids, 4096).parallel
    for bad in ("-1", "0", "4096/1000/s", "16384/8192/x"):
        with pytest.raises(ValueError):
            Plan.parse(bad, ids, 4096)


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
    assert m.rs_parallel and m.rs_gather is not None
    m.rs_parallel = False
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

    # Stagger the new chunks, check every token and then continue from the
    # same GDN / KV state. The sequential reference calls each window alone.
    for n, length, width in ((1, 1033, 512), (4, 773, 256), (1, 1280, 512)):
        rows = [3, 0, 2, 1][:n]
        ids = (torch.arange(n * length).view(n, length) * 7) % 123 + 3
        whole = Batch(m.layout, ids, rows, [0] * n, prefill=True)
        after = Batch(m.layout, ids[:, :1], rows, [length] * n)
        windows = _windows(whole, n * width)
        m.rs_prefill, m.rs_window, m.rs_order = "serial", 0, "wave"
        ref = torch.cat(
            [
                m.forward(Batch(m.layout, ids[:, a:b].contiguous(), rows, [a] * n, prefill=True))
                for a, b in windows
            ],
            dim=1,
        )
        nxt = m.forward(after)
        for order, parallel in (("wave", False), ("stagger", False), ("stagger", True)):
            m.rs_parallel = parallel
            m.rs_prefill, m.rs_window, m.rs_order = "1", n * width, order
            y = m.forward(whole)
            torch.testing.assert_close(y, ref, atol=0, rtol=0)
            torch.testing.assert_close(m.forward(after), nxt, atol=0, rtol=0)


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
        patch.dict(os.environ, {"QWEN_RS_PARALLEL": "1"}),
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

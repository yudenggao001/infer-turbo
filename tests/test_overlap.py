"""CPU validation for the optional TP prefill pipeline."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from qwen_engine.attention import Batch
from qwen_engine.model import Model, Runner
from qwen_engine.overlap import _split, forward
from tests.tiny import tiny


def test_disabled_by_default_and_tp_required(tmp_path, monkeypatch):
    path = tiny(tmp_path)
    monkeypatch.delenv("QWEN_OVERLAP_MIN_TOKENS", raising=False)
    assert not Model(path).overlap_threshold
    monkeypatch.setenv("QWEN_OVERLAP_MIN_TOKENS", "4096")
    with pytest.raises(ValueError, match="Overlapped prefill"):
        Model(path)


@pytest.mark.parametrize("size", [8192, 16384, 16639])
def test_singleton_uses_aligned_continuation(tmp_path, size):
    path = tiny(tmp_path)
    layout = Model(path, max_length=8192).layout
    # Extend only position metadata to cover the production prefill sizes.
    layout.capacity = 32768
    layout.steps = torch.arange(layout.capacity)
    layout.cos = layout.cos.repeat(4, 1)
    layout.sin = layout.sin.repeat(4, 1)
    ids = torch.arange(size).view(1, -1)
    batch = Batch(layout, ids, [0], [0], prefill=True)
    dim, cut, left, right = _split(layout, batch)
    assert dim == 1 and cut == size // 256 * 128
    assert left.fresh.tolist() == [0] and right.fresh is None
    assert left.lengths == right.starts == [cut] and right.lengths == [size]
    torch.testing.assert_close(torch.cat((left.offsets, right.offsets)), batch.offsets)
    torch.testing.assert_close(torch.cat((left.cos, right.cos), 1), batch.cos)


@pytest.mark.parametrize("failure", [False, True])
def test_wait_order_and_cleanup(tmp_path, monkeypatch, failure):
    model = Model(tiny(tmp_path), slots=2)
    batch = Batch(model.layout, torch.ones(2, 7, dtype=torch.long), [1, 0], [0, 0], prefill=True)
    events = []

    def attention(x, b):
        events.append(("attn", b.rows[0]))
        if failure and b.rows == [0]:
            raise ValueError("projection")
        return x.clone()

    def reduce(delta, *, async_op):
        assert async_op
        events.append(("launch", delta[0, 0, 0].item()))

        def wait():
            events.append(("wait", delta[0, 0, 0].item()))
            delta.mul_(2)

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(dist, "all_reduce", reduce)
    layer = SimpleNamespace(pre=torch.clone, post=torch.clone, attn=attention, mlp=torch.clone)
    model.layers, model.norm, model.overlap_serial = [layer, layer], torch.clone, False
    x = torch.tensor([1.0, 2.0]).view(2, 1, 1).expand(-1, 7, 16)
    if failure:
        with pytest.raises(ValueError, match="projection"):
            forward(model, x, batch)
        assert events == [("attn", 1), ("launch", 1), ("attn", 0), ("wait", 1)]
    else:
        torch.testing.assert_close(forward(model, x, batch), x * 81)
        assert events[:5] == [("attn", 1), ("launch", 1), ("attn", 0), ("launch", 2), ("wait", 1)]
        assert [n for e, n in events if e == "wait"] == [1, 2, 3, 6, 9, 18, 27, 54]


@torch.inference_mode()
def _run(path, mode):
    model = Model(path, slots=3, max_length=512, kv_tokens=1920, draft=5, mtp_prefill_kv=True)
    assert model.overlap_threshold == 128
    if mode == "unsplit":
        model.overlap_threshold = 0
    model.overlap_serial = mode == "serial"
    runner = Runner(model)
    layout = model.layout
    layout.blocks.copy_(torch.arange(15).view(5, 3).T)
    delta, attn, mtp = model.layers[0].attn, model.layers[1].attn, model.predictor.attn
    caches = [delta.history, delta.state, attn.k, attn.v, mtp.k, mtp.v]
    for t in caches:
        t.zero_()
    ids = torch.arange(3 * 500).view(3, -1) % 123 + 3
    rows = [2, 0, 1]
    # Split a single sequence, then resume it with two fresh slots and
    # finish at three distinct sequence lengths in permuted physical pages.
    runner.prefill([2], ids[:1, :264], [0], ids[:1, 264:265])
    runner.prefill(rows, ids[:, 264:333], [264, 0, 0], ids[:, 333:334])
    sizes = [47, 116, 7]
    tails = torch.cat([ids[i, 333 : 333 + n] for i, n in enumerate(sizes)]).view(1, -1)
    output = runner.prefill(rows, tails, [333, 69, 69], lengths=sizes)
    snapshots = [t.clone() for t in caches] + [runner.pending.clone()]
    for _ in range(3):
        output.extend(runner.decode(rows))
        snapshots.append(runner.pending.clone())
    return output, snapshots + caches


def _worker(rank, rendezvous, paths, backend="gloo"):
    torch.set_num_threads(1)
    dist.init_process_group(
        backend, init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=90)
    )
    try:
        for path in paths:
            expected, states = _run(path, "serial")
            for mode in ("async", "unsplit"):
                out, observed = _run(path, mode)
                assert out == expected
                atol, rtol = (0, 0) if mode == "async" else (2e-6, 2e-5)
                torch.testing.assert_close(observed, states, atol=atol, rtol=rtol)
    finally:
        dist.destroy_process_group()


def _threaded(_, rendezvous, paths):
    # Windows wheels without a Gloo transport still support a process-local
    # group. Isolate its thread-local backend in a spawned process.
    from torch.testing._internal.distributed import multi_threaded_pg as pg

    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    pg._install_threaded_pg()

    def run(rank):
        try:
            _worker(rank, rendezvous, paths, "threaded")
        except BaseException as exc:
            pg.ProcessLocalGroup.exception_handle(exc)
            raise

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")
def test_tp4_prefill_and_mtp(tmp_path, monkeypatch):
    monkeypatch.setenv("QWEN_OVERLAP_MIN_TOKENS", "128")
    target, workers = _worker, 4
    if sys.platform == "win32":
        try:
            dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")
        except RuntimeError as exc:
            if "unsupported gloo device" not in str(exc):
                raise
            target, workers = _threaded, 1
    paths = [tiny(tmp_path / str(q), quant=q, mtp=True) for q in (False, True)]
    for path in paths:
        cfg = path / "config.json"
        data = json.loads(cfg.read_text(encoding="utf8"))
        # Keep the toy projection widths but allow four independent TP shards.
        data["text_config"].update(linear_num_key_heads=4, linear_key_head_dim=2)
        cfg.write_text(json.dumps(data), encoding="utf8")
    mp.spawn(target, args=((tmp_path / "pg").as_uri(), paths), nprocs=workers)

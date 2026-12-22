"""Compare complete TP2 decoder steps with an unsharded checkpoint on CPU."""

import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file

from qwen_engine.attention import Batch
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from qwen_engine.weights import Weights
from tests.tiny import tiny


def _run(model):
    ids = torch.tensor([[4, 12, 30, 48, 7], [21, 24, 11, 66, 33]])
    logits, winners = [], []
    for start, end in ((0, 4), (4, 5)):
        b = Batch(model.layout, ids[:, start:end], [1, 0], [start, start])
        hidden = model.forward(b)
        local = model.head(hidden)
        if model.tp > 1:
            ranks = [torch.empty_like(local) for _ in range(model.tp)]
            dist.all_gather(ranks, local)
            local = torch.cat(ranks, dim=-1)
        logits.append(local)
        winners.append(model.top1(hidden))
    attn = model.layers[1].attn
    return torch.cat(logits, 1), torch.cat(winners, 1), attn.k[:, :5], attn.v[:, :5]


def _compare_mtp_prefill(path, *, pooled, final):
    options = {"draft": 5, "slots": 2, "max_length": 240, "kv_tokens": 512 if pooled else None}
    full = Runner(Model(path, mtp_prefill_kv=False, **options))
    fast = Runner(Model(path, mtp_prefill_kv=True, **options))
    for runner in (full, fast):
        if pooled:
            runner.model.layout.blocks.copy_(torch.tensor([[2, 0], [1, 3]], dtype=torch.int32))
        attn = runner.model.predictor.attn
        attn.k.zero_()
        attn.v.zero_()

    # Unequal starts, reversed slots, a chunk crossing page boundaries, and a
    # prompt tail whose width may coincide with the captured verify graph.
    widths = []
    mlp = fast.model.predictor.mlp

    def observe(x):
        widths.append(x.size(1))
        return mlp(x)

    fast.model.predictor.mlp = observe
    fast.model.graphs[("draft", 2, 6)] = object()
    ids = (torch.arange(320).view(2, 160) % 125) + 3
    for rows, starts, block, nxt in [
        ([1], [0], ids[:1, :3], ids[:1, 3:4]),
        ([1, 0], [3, 0], ids[:, 3:124], ids[:, 124:125]),
        ([1, 0], [124, 121], ids[:, 124:133], ids[:, 133:134]),
        ([1, 0], [133, 130], ids[:, 133 : 133 + final], None),
    ]:
        assert full.prefill(rows, block, starts, nxt) == fast.prefill(rows, block, starts, nxt)
        normal, compact = full.model.predictor.attn, fast.model.predictor.attn
        torch.testing.assert_close(compact.k, normal.k)
        torch.testing.assert_close(compact.v, normal.v)
        assert widths == ([] if nxt is not None else [1] * 5)
    fast.model.graphs.clear()
    torch.testing.assert_close(fast.pending, full.pending)
    for _ in range(3):
        assert fast.decode([0, 1]) == full.decode([0, 1])
        torch.testing.assert_close(fast.pending, full.pending)


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("final", [1, 6])
def test_mtp_prefill(tmp_path, pooled, final, monkeypatch):
    path = tiny(tmp_path, mtp=True, quant=pooled)
    monkeypatch.setenv("QWEN_MTP_PREFILL_KV", "1")
    assert Model(path, draft=5).mtp_kv is not None
    _compare_mtp_prefill(path, pooled=pooled, final=final)


def _compare_sequence_parallel(model):
    def run(threshold):
        model.sequence_threshold = threshold
        results = []
        # Restore both row order and positions before updating hybrid caches.
        ids = torch.arange(96).view(2, 48) % 111 + 2
        for begin, end in ((0, 24), (24, 47), (47, 48)):
            b = Batch(model.layout, ids[:, begin:end], [1, 0], [begin] * 2)
            results.append(model.forward(b))
        return torch.cat(results, dim=1)

    ref = run(0)
    actual = run(40)
    torch.testing.assert_close(actual, ref)
    model.sequence_threshold = 0


def _compare_packed_tp(path, lookup=False, mtp_steps=None):
    runner = Runner(
        Model(
            path,
            slots=2,
            max_length=64,
            draft=5,
            mtp_prefill_kv=True,
            lookup=lookup,
            mtp_steps=mtp_steps,
        )
    )
    rows, prompts = [1, 0], [[4, 6, 5], [2, 9, 4, 7, 1, 5, 14, 9, 7]]
    expected = []
    for row, tokens in zip(rows, prompts, strict=True):
        expected.extend(runner.prefill([row], torch.tensor([tokens]), [0]))
    expected_drafts = runner.pending.clone()
    expected_next = runner.decode(rows)
    dispatch = Dispatch(runner)
    if runner.model.rank:
        dispatch.follow()
    else:
        try:
            actual = dispatch.prefill(rows, [0, 0], prompts, False)
            proposals = runner.pending.clone()
            first_step = dispatch.decode(rows)
        finally:
            dispatch.stop()
        assert actual == expected and first_step == expected_next
        torch.testing.assert_close(proposals, expected_drafts)


def _worker(rank, rendezvous, paths, backend="gloo"):
    torch.set_num_threads(1)
    expected = [_run(Model(path, slots=2, max_length=16)) for path in paths]
    dist.init_process_group(
        backend, init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        for path, (ref, ids, k, v) in zip(paths, expected):
            _compare_mtp_prefill(path, pooled=True, final=6)
            model = Model(path, slots=2, max_length=64)
            if not model.cfg.num_experts:
                _compare_sequence_parallel(model)
                _compare_packed_tp(path)
                _compare_packed_tp(path, lookup=True)
                _compare_packed_tp(path, mtp_steps=2)
            actual, top1, local_k, local_v = _run(model)
            torch.testing.assert_close(top1, actual.argmax(-1))
            # Dynamic activation scales of row-parallel projections are rank-local.
            # Even with identical weight codes this can move borderline logits.
            quant = model.layers[0].mlp.gate_up.scale is not None
            if quant:
                assert (actual - ref).norm() / ref.norm() < 0.02
                torch.testing.assert_close(top1, ids)
            else:
                torch.testing.assert_close(actual, ref, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(top1, ids)
                # One KV head is replicated. Two KV heads are sliced by rank.
                head = rank if model.cfg.num_key_value_heads > 1 else 0
                torch.testing.assert_close(local_k, k[:, :, head : head + 1])
                torch.testing.assert_close(local_v, v[:, :, head : head + 1])
    finally:
        dist.destroy_process_group()


def _threaded(_, rendezvous, paths):
    # Isolate PyTorch's thread-local process group in a subprocess. This
    # fallback is only used on Windows builds with no Gloo transport.
    from torch.testing._internal.distributed import multi_threaded_pg as pg

    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    pg._install_threaded_pg()

    def run(rank):
        try:
            _worker(rank, rendezvous, paths, "threaded")
        except BaseException as exc:
            pg.ProcessLocalGroup.exception_handle(exc)
            raise

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, [0, 1]))


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")
def test_two_ranks(tmp_path):
    target, workers = _worker, 2
    if sys.platform == "win32":
        # Some Windows CPU wheels register Gloo without a transport backend.
        try:
            dist.ProcessGroupGloo.create_device(hostname="127.0.0.1")
        except RuntimeError as exc:
            if "unsupported gloo device" not in str(exc):
                raise
            target, workers = _threaded, 1
    paths = [
        tiny(tmp_path / "replicated", mtp=True),
        tiny(tmp_path / "sharded", kv=2, moe=True, mtp=True),
        tiny(tmp_path / "w8a8", quant=True, moe=True, mtp=True),
        tiny(tmp_path / "dense_w8a8", quant=True, mtp=True),
    ]
    mp.spawn(target, args=((tmp_path / "pg").as_uri(), paths), nprocs=workers)


@pytest.mark.parametrize("moe", [False, True])
def test_dynamic_checkpoint(tmp_path, moe):
    fp = Model(tiny(tmp_path / "fp", moe=moe), slots=2, max_length=16)
    path = tiny(tmp_path / "w8a8", moe=moe, quant=True)
    model = Model(path, slots=2, max_length=16)
    delta = model.layers[0].attn
    assert delta.proj.weight.dtype == torch.int8 and delta.ab.weight.dtype == torch.float32
    assert delta.proj.scale.shape == (48,) and delta.output.scale is None
    if moe:
        assert model.layers[0].mlp.s1.shape == (4, 24)
    ref, *_ = _run(fp)
    actual, top1, *_ = _run(model)
    assert (actual - ref).norm() / ref.norm() < 0.04
    torch.testing.assert_close(top1, actual.argmax(-1))
    shards = [Weights(path, "cpu", torch.float32, rank, 2) for rank in range(2)]
    prefix = "layers.0.linear_attn.in_proj_qkv"
    rows = [w.matrix(prefix, 0, (8, 8, 16)) for w in shards]
    for column, source in enumerate((delta.proj.weight[:32], delta.proj.scale[:32])):
        for rank, pair in enumerate(rows):
            torch.testing.assert_close(
                pair[column],
                torch.cat([x.chunk(2)[rank] for x in source.split((8, 8, 16))]),
            )


@pytest.mark.parametrize("field", ["input_scale", "weight_offset", "weight_scale"])
def test_reject_unsupported_weights(tmp_path, field):
    path = tiny(tmp_path / "bad", quant=True)
    tensors = load_file(path / "model.safetensors")
    key = "layers.0.linear_attn.in_proj_qkv." + field
    tensors[key] = torch.full((32, 1), 0.0 if field == "weight_scale" else 1.0)
    # The source file is still memory-mapped on Windows.
    dest = tmp_path / "copy"
    dest.mkdir()
    (dest / "config.json").write_bytes((path / "config.json").read_bytes())
    save_file(tensors, dest / "model.safetensors")
    with pytest.raises(ValueError, match="W8A8|scale"):
        Model(dest, max_length=16)

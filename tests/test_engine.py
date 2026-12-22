import json
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest
import torch
from tokenizers import Tokenizer

from qwen_engine import bench
from qwen_engine.model import Model, Runner, verify
from qwen_engine.scheduler import Dispatch, Request, Scheduler
from qwen_engine.server import handler, parse
from tests.tiny import tiny


@pytest.mark.parametrize("quant", [True, False])
def test_greedy_verification_and_chunking(tmp_path, quant):
    path = tiny(tmp_path, mtp=True, quant=quant)
    prompt = torch.tensor([[9, 21, 18, 4, 27, 6, 14], [4, 5, 6, 7, 8, 9, 10]])
    plain = Runner(Model(path, slots=2, max_length=64))
    spec = Runner(Model(path, slots=2, max_length=64, draft=5))
    rows = [1, 0]
    expected = plain.prefill(rows, prompt, [0, 0])
    for _ in range(29):
        for result, chunk in zip(expected, plain.decode(rows)):
            result.extend(chunk)
    for _ in range(2):
        assert spec.prefill(rows, prompt[:, :3], [0, 0], prompt[:, 3:4]) is None
        result = spec.prefill(rows, prompt[:, 3:], [3, 3])
        # Force two accepted prefixes of different lengths, including full acceptance.
        spec.pending[1, 1:] = torch.tensor(expected[0][1:6])
        spec.pending[0, 1:3] = torch.tensor(expected[1][1:3])
        spec.pending[0, 3] = (expected[1][3] + 1) % 128
        while min(map(len, result)) < 27:
            for seq, chunk in zip(result, spec.decode(rows)):
                seq.extend(chunk)
        assert [s[:27] for s in result] == [s[:27] for s in expected]
    assert verify(torch.tensor([[9, 1, 2, 3]]), torch.tensor([[1, 7, 3, 0]]))[1] == [2]


def test_scheduler_recycle_cancel_and_eos(tmp_path):
    m = Model(tiny(tmp_path, mtp=True), slots=2, max_length=32, draft=3)
    s = Scheduler(Dispatch(Runner(m)), chunk=3)
    cancelled = Request([3, 4], 2)
    a = Request([4, 5, 6], 7, True)
    b = Request([3, 4, 5, 6, 7], 9, True)
    for j in [cancelled, a, b]:
        s.incoming.put(j)
    s.step()
    cancelled.cancel.set()
    for _ in range(32):
        s.step()
    assert not s.live
    for j in [a, b]:
        assert j.generated == j.limit
        assert list(j.events.queue)[-1][1] == "length"
    c = Request([8, 9], 8)
    s.live[1] = c
    s._emit([1], [[7, 2, 9]])
    assert c.events.get() == ([7, 2], "stop")
    assert not s.live


def test_http(tmp_path):
    m = Model(tiny(tmp_path, mtp=True), slots=2, max_length=64, draft=2)
    tok = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    s = Scheduler(Dispatch(Runner(m)), chunk=3)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler(s, tok, "qwen36")) as httpd:
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{httpd.server_port}"
            row = {"id": 0, "prompt": [4, 5, 6, 7, 8], "max_tokens": 8, "ignore_eos": True}
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=2) as pool:
                both = [pool.submit(bench.request, base, "qwen36", row) for _ in range(2)]
                while not all(f.done() for f in both):
                    s.step(block=True)
                results = [f.result() for f in both]
            assert len(results[0]["ids"]) == 8
            assert results[0]["ids"] == results[1]["ids"]
            with bench.post(base, "/reset_prefix_cache", {}) as response:
                assert json.load(response)["success"]
            for args in [
                {"prompt": [-1]},
                {"prompt": [True]},
                {"prompt": "t3", "max_tokens": 64},
                {"prompt": [4], "temperature": 1},
            ]:
                with pytest.raises(ValueError):
                    parse({"model": "qwen36", **args}, tok, m, "qwen36")
        finally:
            httpd.shutdown()


def test_page_pool_defers_then_reuses_fragmented_blocks(tmp_path):
    path = tiny(tmp_path, mtp=True)
    m = Model(path, slots=3, max_length=320, draft=5, kv_tokens=384)
    s = Scheduler(Dispatch(Runner(m)), chunk=128)
    first = Request([6] * 30, 4, True)
    second = Request([8] * 119, 8, True)
    last = Request([7] * 123, 17, True)
    for req in [first, second, last]:
        s.incoming.put(req)
    s.step()
    assert s.deferred is last
    assert not s.pool.free
    assert set(s.pool.owned) == {0, 1}
    for _ in range(45):
        s.step()
    assert not s.live and s.deferred is None and sorted(s.pool.free) == [0, 1, 2]
    plain = Runner(Model(path, max_length=320))
    for req in [first, second, last]:
        expected = plain.prefill([0], torch.tensor([req.prompt]), [0])[0]
        for _ in range(req.limit - 1):
            expected += plain.decode([0])[0]
        assert [t for chunk, _ in req.events.queue for t in chunk] == expected


def test_noncontiguous_mtp_page_boundary(tmp_path):
    path = tiny(tmp_path, mtp=True)
    pooled = Model(path, slots=2, max_length=250, draft=5, kv_tokens=512)
    dispatch = Dispatch(Runner(pooled))
    fixed = Runner(Model(path, slots=2, max_length=250, draft=5))
    dispatch.update_blocks(torch.tensor([[2, 0, 0], [1, 3, 0]], dtype=torch.int32))
    ids = torch.randint(3, 100, (2, 125))
    assert dispatch.prefill([0, 1], [0, 0], ids.tolist(), False) == fixed.prefill(
        [0, 1], ids, [0, 0]
    )
    for _ in range(12):
        assert dispatch.decode([1, 0]) == fixed.decode([1, 0])

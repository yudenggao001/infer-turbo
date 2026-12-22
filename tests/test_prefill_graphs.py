"""Exercise both prompt MTP graph routes, including their mutual exclusion."""

from copy import copy
from unittest.mock import Mock

import pytest
import torch

from qwen_engine.draft_window import DraftWindow
from qwen_engine.graphs import capture_prefill_suffix
from qwen_engine.model import Model, Runner
from qwen_engine.prime_prefill import capture_prime
from tests.test_prefill_suffix import enable
from tests.tiny import tiny


def attach_cpu_body(m, key, graph):
    # Keep each graph's real staging and replay method. Replace only the
    # accelerator launch, evaluating the same number of queries on CPU.
    if key[0] == "prime":
        graph.graph.replay.side_effect = lambda: graph.result.copy_(graph.inputs.run(m))
        return
    draft = copy(m)
    draft.mtp_steps -= 1
    draft.graphs = {}

    def body():
        b = graph.inputs.batch
        result = draft.propose(graph.hidden, graph.inputs.tokens, b.rows, b.starts, [1] * key[1])
        graph.result.copy_(result)

    graph.graph.replay.side_effect = body


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("prime", [False, True])
@pytest.mark.parametrize("suffix", [False, True])
def test_single_route_and_exact_history(tmp_path, monkeypatch, dynamic, prime, suffix):
    enable(monkeypatch)
    torch.npu.NPUGraph = Mock
    torch.npu.memory_allocated = lambda: 0
    monkeypatch.setenv("QWEN_MTP_PREFILL_GRAPH", "512" if prime else "0")
    monkeypatch.setenv("QWEN_GRAPH_PREFILL_SUFFIX", "1" if suffix else "0")
    monkeypatch.setenv("QWEN_LOOKUP_EXPAND", "1" if dynamic else "0")
    monkeypatch.setenv("QWEN_LOOKUP_MID", "4" if dynamic else "0")
    m = Model(
        tiny(tmp_path, mtp=True, quant=True),
        max_length=900,
        slots=2,
        kv_tokens=2048,
        draft=31 if dynamic else 7,
        mtp_steps=7,
        mtp_prefill_kv=True,
    )
    m.draft_window = DraftWindow(m.layout, 256)
    m.mtp_tail = m.trim_history = True
    m.fc = Mock(wraps=m.fc)
    m.layout.blocks.copy_(torch.arange(m.layout.num_blocks).view(-1, 2).T)
    capture_prefill_suffix(m, [1, 2], None, Mock())
    capture_prime(m, None)
    full = ("prime", 1, 512)
    single = ("prefill_draft", 1, 7)
    packed = ("prefill_draft", 2, 7)
    assert set(m.graphs) == ({full} if prime else set()) | ({single, packed} if suffix else set())
    for key, graph in m.graphs.items():
        attach_cpu_body(m, key, graph)

    def launch():
        r = Runner(m)
        r.pending.zero_()
        kv = m.predictor.attn
        kv.k.fill_(-13)
        kv.v.fill_(17)
        m.fc.reset_mock()
        ids = torch.arange(600)[None] % 113
        outputs, snapshots, hits = [], [], []

        def step(fn, *args, **kw):
            for g in m.graphs.values():
                g.graph.replay.reset_mock()
            outputs.append(fn(*args, **kw))
            snapshots.append((r.pending.clone(), kv.k.clone(), kv.v.clone()))
            hits.append([k for k, g in m.graphs.items() for _ in range(g.graph.replay.call_count)])

        step(r.prefill, [1], ids[:, :512], [0])
        step(r.decode, [1])
        step(r.prefill, [0], ids[:, :511], [0])
        step(r.prefill, [0], ids[:, :512], [0], ids[:, 512:513])
        step(r.prefill, [0], ids[:, 512:], [512])
        step(r.prefill, [0, 1], ids[:, :23], [0, 0], lengths=[1, 22])
        return outputs, snapshots, [c.args[0].shape for c in m.fc.call_args_list], hits

    graphs = m.graphs
    m.graphs = {}
    expected, saved, shapes, _ = launch()
    m.graphs = graphs
    actual, current, observed, hits = launch()
    one = [single] if suffix else []
    assert hits == [[full] if prime else one, [], one, [], one, [packed] if suffix else []]
    assert actual == expected and observed == shapes
    for before, after in zip(saved, current, strict=True):
        for a, b in zip(before, after, strict=True):
            assert torch.equal(a, b)

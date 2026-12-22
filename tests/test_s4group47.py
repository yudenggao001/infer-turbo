import json
from contextlib import nullcontext
from time import perf_counter
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist

from qwen_engine.model import Runner
from tests import s4group47_ab as group
from tests.s4pack_replay import env, joined_modes


@pytest.fixture
def setup(monkeypatch):
    for key, value in {
        **env(),
        **joined_modes(10)["full"],
        "QWEN_MTP_WINDOW": "16384",
        "QWEN_GRAPH_PREFILL_SUFFIX": "1",
        "QWEN_FIA_STEP": "2",
        "QWEN_FIA_ROWS": "20",
        "QWEN_GRAPH_CHAIN": "1",
        "QWEN_GRAPH_INPUTS": "1",
        "QWEN_PREFILL_QK": "1",
        "QWEN_OVERLAP_MIN_TOKENS": "4096",
        "HCCL_DETERMINISTIC": "strict",
    }.items():
        monkeypatch.setenv(key, value)
    group.validate_env()
    monkeypatch.setattr(
        torch, "npu", NS(synchronize=lambda: None, Stream=object, stream=nullcontext), raising=False
    )
    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(dist, "broadcast", lambda value, rank: None)
    monkeypatch.setattr(dist, "all_gather_into_tensor", lambda out, x: out.copy_(x))

    def target(model, kind, n, width, stream, update):
        assert kind == "target" and width == 8
        step = model.fia_narrow if n in (3, 4) and model.fia_narrow else model.fia_step
        b = NS(fia_step=step, ids=torch.ones(n, 8), fia_table=object(), fia_ends=[8])
        kw = {"block_table": b.fia_table, "sparse_mode": 3, "actual_seq_lengths": b.fia_ends}
        return NS(
            b=b,
            tasks=[(None, None, kw, None)] * 16,
            update=update,
            result=(torch.zeros(n, 8, 2, dtype=torch.bfloat16), None),
            verification=torch.zeros(2, n, 8, dtype=torch.long),
        )

    monkeypatch.setattr("qwen_engine.graphs.DecodeGraph", target)
    m = NS(
        tp=1,
        rank=0,
        device="cpu",
        draft=7,
        mtp_kv=object(),
        mtp_steps=7,
        expand=False,
        direct=0,
        lookup=False,
        max_length=75808,
        layout=NS(slots=8, pooled=False),
        cfg=NS(q4=False, num_experts=0, stop_ids=set()),
        fia_step=2,
        fia_narrow=0,
        graphs={},
    )
    for n in range(1, 9):
        m.graphs["target", n, 8] = target(m, "target", n, 8, None, object())
        m.graphs["draft", n, 8] = object()
        m.graphs["prefill_draft", n, 7] = NS(replay=lambda: None)
    return m


@pytest.mark.parametrize(
    "name,value",
    [
        ("QWEN_REFILL_FULL_ROUNDS", "0"),
        ("QWEN_DRAFT_OVERLAP", "1"),
        ("QWEN_FIA_NARROW", "4"),
        ("QWEN_PREFILL_PAIR", "1"),
        ("QWEN_FIA_STEP", "4"),
        ("QWEN_JOIN_DECODE", "0"),
    ],
)
def test_wrong_environment(monkeypatch, setup, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        group.validate_env()


def test_switch_and_restore(setup):
    m = setup
    original = m.graphs.copy()
    base, alt = group.capture_variants(m, ["b34", "b58", "b38"])
    assert len(base) == len(alt) == 6
    assert len(group.capture_variants(m, ["b34"])[1]) == 2
    assert m.fia_step == 2 and m.fia_narrow == 0
    for variant in ("b38", "b34", "b58", "base"):
        group.select(m, (base, alt), variant)
        for key, graph in original.items():
            if key[0] == "target" and key[1] in group.GROUPS[variant]:
                assert m.graphs[key].b.fia_step == 4
                assert m.graphs[key].update is graph.update
            else:
                assert m.graphs[key] is graph


@pytest.mark.parametrize("n", [3, 4, 5, 8])
def test_reset_on_capture_error(setup, n):
    def bad(*args):
        raise RuntimeError

    with pytest.raises(RuntimeError):
        group.capture_one(setup, n, None, bad)
    assert setup.fia_step == 2 and setup.fia_narrow == 0


@pytest.mark.parametrize("error", ["none", "hidden", "verification", "output", "later"])
def test_cpu_sweep(setup, monkeypatch, capsys, error):
    # Actual Dispatch, Scheduler, AuditRunner, Drive, scoring and ABBA. Only device
    # work, collective transfer, token decoding and the NPU graph bodies are fakes.
    # The fake stream can finish within one Windows monotonic() tick.
    for module in ("tests.s4pack_ab", "tests.coalesce_ab", "qwen_engine.scheduler"):
        monkeypatch.setattr(f"{module}.monotonic", perf_counter)
    m = setup
    banks = group.capture_variants(m, ["b34", "b58", "b38"])
    _, alt = banks
    if error == "hidden":
        alt["target", 8, 8].result[0][-1, -1, -1] = -0.0
    if error == "verification":
        alt["target", 8, 8].verification[-1, -1, -1] = 1

    def prefill(self, rows, tokens, starts, **kwargs):
        self.model.graphs["prefill_draft", len(rows), 7].replay()
        return [[1] for _ in rows]

    def decode(self, rows, *, width=None):
        self.last_width = 8
        graph = self.model.graphs["target", len(rows), 8]
        changed = graph.b.fia_step == 4 and len(rows) == 8
        if error == "later":
            changed = changed and type(self) is Runner
        elif error != "output":
            changed = False
        return [[2 + int(changed)] for _ in rows]

    monkeypatch.setattr(Runner, "prefill", prefill)
    monkeypatch.setattr(Runner, "decode", decode)
    flow = {"order": list(range(24)), "arrivals_ms": [0] * 8}
    rows = [
        {
            "id": i,
            "prompt": [3] * (32 + i),
            "max_tokens": (4 if i % 8 < 4 else 7),
            "ignore_eos": True,
            "task": "trec",
            "reference_answers": ["text"],
        }
        for i in range(24)
    ]
    warm = [{"prompt": [7] * 32, "max_tokens": 8, "ignore_eos": True} for _ in range(8)]
    tokenizer = NS(decode=lambda ids, **kw: "text")
    args = NS(groups=["b34", "b58", "b38"], audit_only=False, pairwise=False, repeat=1)
    if error == "later":
        with pytest.raises(RuntimeError, match="timed stream"):
            group.sweep(m, banks, args, rows, warm, flow, 1, tokenizer)
        return
    group.sweep(m, banks, args, rows, warm, flow, 1, tokenizer)
    data = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    audits = [v for v in data if v["phase"] == "audit"]
    assert len(audits) == 4
    assert all("wall_s" not in v for v in audits)
    expected = args.groups if error == "none" else ["b34"]
    assert [v["mode"] for v in audits if v["ok"]] == ["base", *expected]
    timed = [v for v in data if v["phase"] == "time"]
    assert [v["mode"] for v in timed] == group.schedule(expected, False)[0]
    assert all(v["quality_pct"] == 100 and v["output_tokens"] == 132 for v in timed)
    assert len([v for v in data if v["phase"] == "summary"]) == len(expected)


def test_pairwise():
    assert group.schedule(["b34", "b58"], True) == [
        ["base", "b34", "b34", "base"],
        ["base", "b58", "b58", "base"],
    ]


def test_summarize():
    def sample(seconds):
        return {
            "wall_s": seconds,
            "output_tokens": 24,
            "prefill_ms": 100,
            "decode_ms": 2,
            "ttft_ms": 10,
            "tpot_ms": 1,
            "quality_pct": 70,
            "decode_calls_by_batch": {1: 2, 3: 2, 4: 4, 5: 3},
            "decode_ms_by_batch": {1: 7, 3: 20, 4: 5, 5: 22},
        }

    data = group.summarize({"base": [sample(3), sample(5)], "b34": [sample(2), sample(2)]}, "b34")
    assert data["base"]["tok_s"] == 6
    assert data["base"]["affected_calls"] == 6 and data["base"]["affected_ms"] == 25
    assert data["ratio"] == 2 and data["saved_ms"]["total_ms"] == 2000


def test_prefill_flags_and_reset():
    model = NS()
    for group_name, expected in [
        ("both", (True, True)),
        ("parallel", (True, False)),
        ("pad", (False, True)),
        ("repeat", (False, False)),
        ("base", (False, False)),
    ]:
        group.select(model, None, group_name)
        assert (model.rs_parallel, model.rs_attn_pad) == expected
    with pytest.raises(ValueError):
        group.select(model, None, "b34")
    argv = ["--model", "m", "--inputs", "i", "--flows", "f", "--groups"]
    assert group.options(argv + ["repeat", "pad"]).groups == ["repeat", "pad"]
    with pytest.raises(SystemExit):
        group.options(argv + ["pad", "b34"])


def test_compare_records():
    from tests.s4pack_trace import compare_records

    p = {
        "rows": [2],
        "starts": [1024],
        "accepted": [[3, 5]],
        "drafts": [[0, 3, 9, 8]],
        "targets": [[3, 5, 7, 1]],
        "hidden": [[0, 0, 0, 0]],
    }
    q = dict(p, drafts=[[0, 3, 8, 7]], targets=[[3, 5, 8, 9]], hidden=[[0, 0, 1, 1]])
    clean = compare_records([p], [p])
    assert clean["all_shapes"] and not clean["first_change"]
    diff = compare_records([p], [q])
    assert not any(diff["delta_in_accepted"].values())
    assert diff["delta"] == dict.fromkeys(["drafts", "targets", "hidden"], 2)
    assert diff["first_change"]["drafts"] == [1, 1, 3, 2, 2]
    alt = dict(q, accepted=[[4]], targets=[[4, 2, 5, 0]])
    mismatch = compare_records([p], [alt])
    assert mismatch["changed_counts"] == mismatch["changed_accepted_rows"] == 1
    assert mismatch["delta_in_accepted"]["targets"] == 1
    for other in ([], [dict(q, rows=[1])], [dict(q, starts=[1025])]):
        x = compare_records([p], other)
        assert not x["all_shapes"] and not x["prefix_packets"]

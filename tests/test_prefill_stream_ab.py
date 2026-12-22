from types import SimpleNamespace as NS

import pytest

from tests.prefill_stream_ab import Plan, combinations, parse_draft, quality


def test_apply_on_all_ranks(monkeypatch):
    plan = Plan.parse("20480/10240/1/1/0")
    model = NS(layers=[NS(attn=NS(fused_qk=NS(prefill=True))) for _ in range(16)])
    monkeypatch.setenv("QWEN_DECODE_FIRST_MIN_TOKENS", "0")
    with pytest.raises(ValueError, match="PARALLEL"):
        plan.apply(model)
    model.rs_gather = object()
    plan.apply(model)
    assert model.rs_window == 10240 and model.rs_parallel
    assert not any(layer.attn.fused_qk.prefill for layer in model.layers)
    Plan.parse("20480/0/4096/0/1").apply(model)
    assert not model.rs_parallel and all(layer.attn.fused_qk.prefill for layer in model.layers)


@pytest.mark.parametrize("bad", ["4/2", "20480/10241/1/0/1", "8192/10240/0/1/1", "20480/0/0/2/1"])
def test_invalid(bad):
    with pytest.raises(ValueError):
        Plan.parse(bad)


def test_stop_and_aggregate():
    row = {"max_tokens": 8, "task": "hotpotqa", "reference_answers": ["yes"]}
    tokenizer = NS(decode=lambda *a, **kw: "yes")
    assert quality("S4", [row], [[1, 2]], tokenizer) == {"score_pct": 100, "alerts": 0, "capped": 0}
    assert quality("S5", [{"max_tokens": 32}], [[5] * 32], None) == {
        "score_pct": None,
        "alerts": 1,
        "capped": 1,
    }


def test_s4_sweep():
    cfg = Plan.parse("20480/16384/1/0/0")
    args = NS(plans=[cfg], drafts=None, case="S4", mtp=7)
    assert list(combinations(args)) == [(cfg, None)]
    args.drafts = [parse_draft("7/4096"), parse_draft("4/2048")]
    assert list(combinations(args)) == [(cfg, (7, 4096)), (cfg, (4, 2048))]
    for bad in ["8/512", "0/8192", "2/4176", "2/128"]:
        with pytest.raises(ValueError):
            parse_draft(bad)
    args.case = "S5"
    with pytest.raises(ValueError):
        list(combinations(args))

from types import SimpleNamespace as NS

import pytest

from tests import rollout_ab as sweep


def test_disjoint_frozen_cohorts():
    rows = list(range(32))
    first = sweep.cohort(rows, 4, 0, 16)
    second = sweep.cohort(rows, 4, 16, 0)
    assert second == sweep.cohort(rows, 4, 16, 16)
    assert first + second == sweep.cohort(rows, 4, 0, 0) == rows
    for offset, limit in ((-1, 4), (29, 0), (16, 17), (0, -1), (0, 3)):
        with pytest.raises(ValueError):
            sweep.cohort(rows, 4, offset, limit)


def test_capture_plan_independent_of_rank_local_outputs():
    configs = [(7, 16384), (7, 10240), (7, 16384), (5, 16384), (7, 16384)]
    for _ in range(4):
        assert [capture for _, _, capture in sweep.capture_plan(configs)] == [
            True,
            False,
            False,
            True,
            True,
        ]


def test_compare_only_reports_locations_and_counts():
    data = sweep.compare([[200, 100], [300, 400]], [[200, 100], [300, 100]])
    assert data == {
        "positions": 4,
        "matching_requests": 1,
        "first_differences": [None, 1],
        "max_token_share": 0.5,
    }
    with pytest.raises(ValueError):
        sweep.compare([[1]], [[1], [2]])
    with pytest.raises(ValueError):
        sweep.compare([[1]], [[1, 2]])


def test_interleaved_observer(monkeypatch):
    rows = [{"prompt": [11], "max_tokens": 3} for _ in range(3)]
    jobs = [NS(prompt=row["prompt"], generated=0) for row in rows]
    scheduler = NS(live={1: jobs[0], 0: jobs[1]})

    def advance(owner, slots, packets):
        for slot, output in zip(slots, packets, strict=True):
            job = owner.live[slot]
            job.generated = min(job.generated + len(output), 3)
            if job.generated == 3:
                del owner.live[slot]

    def stream(*args):
        sweep.StreamStats._emit(scheduler, [0, 1], [[4], [1, 2, 3, 90]])
        scheduler.live[1] = jobs[2]
        sweep.StreamStats._emit(scheduler, [1, 0], [[7, 8, 9, 80], [5, 6, 70]])
        return {"elapsed": 2}

    monkeypatch.setattr(sweep, "continuous", stream)
    monkeypatch.setattr(sweep.StreamStats, "_emit", advance)
    out, stats = sweep.observed(None, rows, 32, 2)
    assert out == [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert stats == {"elapsed": 2}
    assert sweep.StreamStats._emit is advance


@pytest.mark.parametrize("raw", ["0/512", "7/512", "32/128", "64/300", "64", "4096/512/9"])
def test_invalid_draft(raw):
    with pytest.raises(ValueError):
        sweep.parse_draft(raw)


def test_draft_sweep_keeps_target(monkeypatch):
    model = NS(
        cfg=NS(vocab_size=131072),
        rank=0,
        tp=4,
        device="cpu",
        layout=object(),
        mtp_steps=7,
        max_length=5000,
        head="target",
        draft_head=("lm_head", 98304),
        draft_vocab=98304,
        draft_window=NS(tokens=2048),
        graphs={"old": 1},
    )
    monkeypatch.setattr(sweep.torch, "npu", NS(synchronize=lambda: None), raising=False)
    monkeypatch.setattr(sweep.dist, "barrier", lambda: None)
    monkeypatch.setattr(sweep, "Weights", lambda *args: NS(proposal_prefix=lambda *args: args))
    monkeypatch.setattr(sweep, "DraftWindow", lambda layout, n: NS(tokens=n))
    args = [sweep.parse_draft(p) for p in ["32768/512", "98304/2048"]]
    plans = sweep.draft_configs(model, None, args)
    for vocab, window in [(98304, 2048), *args]:
        assert next(plans) == (7, None, True)
        assert model.draft_vocab == vocab and model.draft_window.tokens == window
        assert model.draft_head == ("lm_head", vocab) and model.head == "target"
        assert not model.graphs
        model.graphs["old"] = 1
    with pytest.raises(StopIteration):
        next(plans)
    with pytest.raises(ValueError):
        list(sweep.draft_configs(model, None, [(200000, 4096)]))


@pytest.mark.parametrize("bad", ["2/12/70/4", "8/7/50/8", "16/16/0/17", "12/0/101/0", "16/0/25"])
def test_lookup_guards(bad):
    with pytest.raises(ValueError):
        sweep.parse_lookup(bad)


def test_lookup_sweep_uses_same_graphs():
    m = NS(mtp_steps=7, direct=12, row_lookup=0, expand_percent=25, post_lead=0)
    proposed = [sweep.parse_lookup(x) for x in ["8/8/50/0", "12/0/50/8"]]
    original = (12, 0, 25, 0)
    for i, ((steps, window, recapture), want) in enumerate(
        zip(sweep.lookup_configs(m, proposed), [original, *proposed, original], strict=True)
    ):
        assert steps == 7 and window is None and recapture == (i == 0)
        assert (m.direct, m.row_lookup, m.expand_percent, m.post_lead) == want

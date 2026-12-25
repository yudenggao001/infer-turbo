"""CPU checks only. No downloads, Ascend imports, service or real benchmark."""

from argparse import Namespace
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pytest

from qwen_engine.bench import CASES
from tools.rsi import __main__ as cli
from tools.rsi import device
from tools.rsi.policy import (
    CONFIG,
    FULL,
    MTP,
    NATIVE,
    RESULTS,
    ROOT,
    archive,
    check_prefix,
    decide,
    digest,
    fresh_case,
    quality,
    read,
    replay,
    save,
)


def test_saved_versions():
    data = replay()
    rows = data["records"]
    assert data["positions"] == 4055 and rows["0.1.34"]["positions"] == 7132
    assert rows["0.1.32"]["faster"] == []
    assert rows["0.1.33"]["faster"] == ["S3"]
    assert rows["0.1.34"]["faster"] == ["S1", "S3"]
    assert rows["0.1.34"]["status"] == "keep_best"
    assert rows["0.1.34"]["reuse"]["source"] == "0.1.33"
    current = rows["0.1.35"]
    assert current["quality"]["correct"] == 1273
    assert current["quality"]["macro"] == 52.3981
    assert current["quality"]["passed"] and current["positions"] == 7132
    if (RESULTS / "0.1.35.json").exists():
        assert set(current["cases"]) == set(CASES)
    else:
        assert current["status"] == "awaiting_http" and "cases" not in current


def test_refine_budget_controls_args_and_rejects_incomplete_trials(tmp_path):
    from tools.rsi.refine import CHUNKS, refine

    case = read(RESULTS / "0.1.36-profiling.json")["cases"]["S4"]
    path = tmp_path / "routecandidateS4.repeat.json"
    save(path, dict(case, settings={"--chunk": "20480"}))
    with pytest.raises(ValueError, match="incomplete"):
        refine({"budget": tmp_path})
    for size in sorted(CHUNKS["--chunk"]):
        save(
            tmp_path / f"routecandidateS4.b{size}.json",
            dict(case, settings={"--chunk": size}, synchronized_wall_ms=float(size)),
        )
    cfg, details = refine({"budget": tmp_path})
    stage = cfg["scenarios"]["S4"]
    args = stage["serve_args"]
    assert details["selected"]["S4"] == {"--chunk": "18432"}
    assert "--chunk" not in stage["env"] and args[args.index("--chunk") + 1] == "18432"
    save(path, dict(case, settings={"--chunk": "8192"}))
    with pytest.raises(ValueError, match="unexpected change"):
        refine({"budget": tmp_path})


def test_compare_node_local_controls():
    from tools.rsi.refine import compare_nodes

    def sample(node, ms, **env):
        return {"node": node, "wall_ms": ms, "env": env, "emitted": 42}

    trials = [
        sample("a", 200),
        sample("a", 170, group="one"),
        sample("b", 100),
        sample("b", 98, group="two"),
    ]
    assert compare_nodes(trials, 42) == {"group": "one"}
    assert trials[1]["wall_ms"] == 170
    trials.append(dict(sample("a", 500), rank0={"retries": 3}))
    assert compare_nodes(trials, 42) == {"group": "one"}
    assert trials[1]["relative_wall"] == 0.85
    with pytest.raises(ValueError, match="same node"):
        compare_nodes(trials[1:], 42)


def test_quality_gate():
    ref = FULL["qweninfer"]
    gsm = dict(ref["gsm8k"], correct=1271)
    lb = deepcopy(ref["longbench_v1"])
    assert quality(gsm, lb)["passed"]
    bad = quality(dict(gsm, correct=1270), lb)
    assert (
        decide(bad, lambda: pytest.fail("timed before accuracy"), {}, "mtp")["status"]
        == "reject_accuracy"
    )
    for task in lb["tasks"].values():
        task["score"] = 52.0043
    lb["macro"] = 52.0043
    assert quality(gsm, lb)["passed"]
    for task in lb["tasks"].values():
        task["score"] = 52.0042
    lb["macro"] = 52.0042
    assert not quality(gsm, lb)["passed"]
    with pytest.raises(ValueError):
        quality(gsm, dict(lb, count=24))


def test_profile_routes_require_consumed_tokens():
    from tools.rsi.publish import validate_trace

    trace = {
        "case": "S5",
        "requests": 8,
        "concurrency": 1,
        "input_sha256": NATIVE["S5"]["data_sha256"],
        "counts": {
            "calls": 2,
            "decode_dspark": 1,
            "decode_mtp": 1,
            "dspark_emitted": 2,
            "dspark_verified": 3,
            "dspark_proposed": 7,
            "corrections": 2,
        },
        "outputs": {"all": {"emitted": 12}},
    }
    assert validate_trace("S5", trace) == "dynamic"
    for key, value in (
        ("dspark_emitted", 0),
        ("calls", 1),
        ("dspark_verified", 1),
        ("corrections", 3),
    ):
        bad = deepcopy(trace)
        bad["counts"][key] = value
        with pytest.raises(ValueError):
            validate_trace("S5", bad)


def test_prefix_logs_and_scorer_identity(tmp_path):
    from tools.rsi.candidate import prefix_line
    from tools.rsi.reconcile import equivalent

    a, b = tmp_path / "left", tmp_path / "right"
    a.write_bytes(b"test\r\n")
    b.write_bytes(b"test\n")
    assert equivalent(a, b)
    row = 'AUDIT {"case":"S4","offset":0,"positions":512,"mismatches":0}\n'
    a.write_text(row)
    assert not equivalent(a, b)
    assert prefix_line(a, "S4")["positions"] == 512
    with pytest.raises(ValueError):
        prefix_line(a, "S1")
    a.write_text(row + row)
    with pytest.raises(ValueError):
        prefix_line(a, "S4")


def test_trial_selection_uses_completed_volume_and_median():
    from tools.rsi.select_profile import choose

    rows = [{"env": {"K": "A"}, "emitted": 512, "wall_ms": value} for value in [6, 12, 13]]
    rows.append({"env": {"K": "B"}, "emitted": 512, "wall_ms": 10})
    rows.append({"env": {"K": "C"}, "emitted": 511, "wall_ms": 2})
    assert choose(rows, 512) == {"K": "B"}
    with pytest.raises(ValueError):
        choose(rows, 513)


def test_longbench_shards_require_matching_wheel_and_disjoint_ids(tmp_path):
    from tools.rsi import partition

    meta = {
        "wheel_sha256": "wheel",
        "engine_commit": "r",
        "predict_sha256": "p",
        "score_sha256": "s",
    }
    save(tmp_path / "run.json", meta)
    for i, (a, b) in enumerate(partition.BOUNDS):
        d = tmp_path / f"part{i}"
        d.mkdir()
        p = d / "lb.pred.jsonl"
        p.write_bytes(b"".join(b'{"id":%d}\n' % j for j in range(a, b)))
        save(d / "ready.json", {"identity": meta, "part": i, "count": b - a, "sha256": digest(p)})
    partition.merge(tmp_path)
    assert len((tmp_path / "lb/lb.pred.jsonl").read_bytes().splitlines()) == 4750
    manifest = read(d / "ready.json")
    save(d / "ready.json", dict(manifest, identity=dict(meta, wheel_sha256="different")))
    with pytest.raises(ValueError, match="provenance"):
        partition.merge(tmp_path)
    p.write_bytes(p.read_bytes().replace(b'{"id":2350}', b'{"id":1234}'))
    save(d / "ready.json", dict(manifest, sha256=digest(p)))
    with pytest.raises(ValueError, match="duplicate"):
        partition.merge(tmp_path)


def test_35_report_has_real_routes():
    if not (RESULTS / "0.1.35.json").exists():
        pytest.skip("requires the complete HTTP archive")
    from tools.rsi.publish import validate_trace
    from tools.rsi.report import report

    data = read(RESULTS / "0.1.35.json")
    audit = read(RESULTS / "0.1.35-profiling.json")
    assert data["faster_than_mtp"] == ["S1", "S2", "S3"] and not data["throughput_goal_met"]
    assert all(validate_trace(k, t) == data["cases"][k]["route"] for k, t in audit["cases"].items())
    assert "52.3981" in report()


def test_measured_panels_keep_each_host_and_protocol_separate():
    from tools.rsi.html_report import report_data
    from tools.rsi.measurements import PRIMARY

    data = report_data()
    groups = {}
    for row in data["rows"]:
        k = row["case"]
        key = row["version"], row["node"], row["panel"]
        group = groups.setdefault(key, {})
        assert k not in group and row["version"] in PRIMARY
        group[k] = row
        assert row["tok_s"] == pytest.approx(row["tokens"] / row["wall_s"])
        for t in ("ttft_ms", "tpot_ms", "p95_ttft_ms", "p95_tpot_ms"):
            assert row["mtp_" + t + "_drop_pct"] == pytest.approx(
                100 * (1 - row[t] / row["mtp_" + t])
            )
        count = row["rounds"]
        if row["panel"] == "with_restarts":
            assert count == (3 if k in ("S2", "S4", "S5") else 1)
        else:
            assert count == (1 if row["panel"] == "first" else 3)
        assert row["requests"] == CASES[k].requests * count
    assert groups and all(set(g) == set(CASES) for g in groups.values())
    for v, profiles in data["profile"].items():
        recorded = read(RESULTS / f"{v}-profiling.json")["cases"]
        for k, p in profiles.items():
            assert sum(p["tokens"]) == recorded[k]["outputs"]["all"]["emitted"]
        assert len(data["tasks"][v]) == 21 and data["accuracy"][v]["positions"] == 7132


def test_pinned_wheel_reuses_operations_without_profiles(tmp_path, monkeypatch):
    import hashlib
    import json
    from zipfile import ZipFile

    from tools import build_ascend_wheel as builder

    base = tmp_path / "base.whl"
    bundle = tmp_path / "bundle"
    prefix = "qwen_engine/_ascend/"
    monkeypatch.setattr(builder, "version", lambda name: "test-version")

    def write(name):
        expected = hashlib.sha256(b"op").hexdigest()
        assets = {
            "requires": dict.fromkeys(("torch", "torch-npu"), "test-version"),
            "sha256": {name: expected, "dspark.json": "skip", "mtp.json": "skip"},
        }
        with ZipFile(base, "w") as z:
            z.writestr(prefix + name, b"op")
            z.writestr(prefix + "runtime.json", json.dumps(assets))

    write("lib/operator.so")
    with pytest.raises(ValueError, match="checksum"):
        builder.reuse_operators(base, "f" * 64, bundle)
    assert not bundle.exists()
    builder.reuse_operators(base, digest(base), bundle)
    assert (bundle / "lib/operator.so").read_bytes() == b"op" and not (
        bundle / "dspark.json"
    ).exists()
    write("../other.txt")
    with pytest.raises(ValueError, match="operator path"):
        builder.reuse_operators(base, digest(base), bundle)
    assert not (tmp_path / "other.txt").exists()


def test_prefix():
    audit = read(RESULTS / "0.1.35-checks.json")["same_prefix"]
    assert check_prefix(audit) == 7132
    audit["S1"]["mismatches"] = 1
    with pytest.raises(ValueError):
        check_prefix(audit)
    del audit["S1"]
    with pytest.raises(ValueError):
        check_prefix(audit)


def win(best):
    rows = deepcopy(best)
    for x in rows.values():
        x["tok_s"] *= 1.05
        x["wall_s"] /= 1.05
    return rows


def test_no_latency_or_scenario_masking():
    best = archive(MTP)
    rows = win(best)

    def judge():
        return decide({"passed": True}, lambda: rows, best, "dspark")

    assert judge()["status"] == "eligible"
    rows["S4"]["p95_tpot_ms"] += 1
    assert judge()["status"] == "review_latency"
    rows["S2"] = best["S2"]
    assert judge()["status"] == "keep_best"


def raw_case(k):
    case = CASES[k]
    samples = [
        {
            "id": n,
            "ttft_ms": 10,
            "last_ms": 100,
            "finish": "length",
            "output_tokens": case.output_len or 100,
            "repetitive": False,
            "score": 1.0,
        }
        for n in range(case.requests)
    ]
    return {
        "config": dict(CONFIG, client_sha256=digest(ROOT / "qwen_engine/bench.py")),
        "cases": {
            k: {
                "data_sha256": NATIVE[k]["data_sha256"],
                "rounds": [{"wall_s": 0.5, "samples": samples}],
                "summary": {"tok_s": 999999},
            }
        },
    }


def test_raw_metrics_and_identity():
    k = "S5"
    raw = raw_case(k)

    def check():
        return fresh_case(k, raw, list(range(8)), raw["config"]["client_sha256"], 1)

    assert check()["tok_s"] == 4800
    raw["cases"][k]["rounds"][0]["samples"].reverse()
    with pytest.raises(ValueError):
        check()
    raw["cases"][k]["rounds"][0]["samples"].reverse()
    raw["cases"][k]["data_sha256"] = "changed"
    with pytest.raises(ValueError):
        check()


@pytest.fixture
def session(tmp_path, monkeypatch):
    args = Namespace(
        session=tmp_path / "lab",
        model=tmp_path,
        data=tmp_path,
        inputs=tmp_path,
        dspark=None,
        attempts=4,
        rounds=1,
        action="trial",
        wheel=tmp_path / "a.whl",
        checks=tmp_path / "checks.json",
        trace=tmp_path / "hit.json",
        hypothesis="test",
    )
    args.wheel.write_bytes(b"synthetic fixture")
    sha = digest(args.wheel)
    checks = read(RESULTS / "0.1.35-checks.json")
    save(args.checks, dict(checks, wheel_sha256=sha))
    save(
        args.trace,
        {"case": "S4", "hits": 8, "wheel_sha256": sha, "profile": "mtp", "probe": "join"},
    )
    monkeypatch.setattr(cli, "preflight", lambda _: None)
    cli.init(args)
    return args


def simulate(plan, folder, wheel, audit, best):
    ref = FULL["qweninfer"]
    return decide(quality(ref["gsm8k"], ref["longbench_v1"]), lambda: win(best), best, "mtp")


@pytest.mark.parametrize("confirm_ok", [True, False])
def test_best_only_after_independent_confirmation(session, confirm_ok):
    a = session
    assert cli.run_round(a, simulate) == "eligible"
    path = a.session / "state.json"
    assert read(path)["best"] == MTP
    with pytest.raises(ValueError, match="pending"):
        cli.run_round(a, simulate)
    a.action = "confirm"

    def confirm(*args):
        rec = simulate(*args)
        if not confirm_ok:
            rec["status"] = "keep_best"
        return rec

    cli.run_round(a, confirm)
    state = read(path)
    assert state["pending"] is None
    assert state["best"] == ("002-confirm" if confirm_ok else MTP)


def test_mismatched_evidence_and_frozen_plan(session):
    a = session
    save(a.trace, dict(read(a.trace), hits=0))
    with pytest.raises(ValueError, match="hit evidence"):
        cli.run_round(a, simulate)
    save(a.trace, dict(read(a.trace), hits=1))
    assert cli.run_round(a, simulate) == "eligible"
    a.action = "confirm"
    (a.session / "001-trial" / a.wheel.name).write_bytes(b"different")
    with pytest.raises(ValueError, match="another wheel"):
        cli.run_round(a, simulate)
    save(a.session / "plan.json", {})
    with pytest.raises(ValueError, match="changed"):
        cli.run_round(a, simulate)


def test_failed_measurement_keeps_best(session):
    def crashed(*args):
        raise TimeoutError("server timed out")

    with pytest.raises(TimeoutError):
        cli.run_round(session, crashed)
    state = read(session.session / "state.json")
    assert state["attempts"] == 1 and state["best"] == MTP and state["active"] is None
    assert (session.session / "001-trial/failure.json").is_file()


@pytest.mark.parametrize("correct", [1270, 1273])
def test_wheel_stage_order(monkeypatch, session, correct):
    calls = []

    @contextmanager
    def fake_server(plan, target, folder, case, label):
        calls.append((case, label))
        yield {"SERVED_NAME": "qwen36", "URL": "loopback"}

    def fake_command(args, log, cwd, env, timeout):
        if "pip" in args:
            dest = Path(args[-2]) / "qwen_engine/_ascend"
            dest.mkdir(parents=True)
            save(dest / "mtp.json", read(ROOT / "profiles/910b4-tp4.json"))
        elif "qwen_engine.bench" in args:
            save(Path(args[-1]), raw_case(args[args.index("--cases") + 1]))
        elif args[0].endswith("score.py"):
            ref = FULL["qweninfer"]
            data = dict(ref["gsm8k"], correct=correct) if args[1] == "gsm" else ref["longbench_v1"]
            save(cwd / (args[1] + ".summary.json"), data)

    monkeypatch.setattr(device, "server", fake_server)
    monkeypatch.setattr(device, "command", fake_command)
    monkeypatch.setattr(
        device, "preflight", lambda _: {k: list(range(c.requests)) for k, c in CASES.items()}
    )
    monkeypatch.setattr(Path, "symlink_to", lambda *args: None)
    result = cli.run_round(session)
    assert calls[:2] == [("S3", "gsm"), ("S4", "lb")]
    if correct == 1270:
        assert len(calls) == 2 and result == "reject_accuracy"
    else:
        assert calls[2:] == [(k, k) for k in CASES]
        assert result == "eligible"

"""Run with python -m tools.rsi. See RSI.md for the experiment protocol."""

import argparse
import shutil
import sys
import time
from pathlib import Path

from qwen_engine.bench import CASES, require

from .device import check_artifact, execute, preflight
from .policy import MTP, RESULTS, ROOT, TIMES, archive, digest, read, replay, save


def protocol():
    files = [
        ROOT / "qwen_engine/bench.py",
        *sorted((ROOT / "tools/rsi").glob("*.py")),
        *sorted((ROOT / "tools/evaluation").glob("*.py")),
    ]
    files.extend(
        RESULTS / name
        for name in (
            "vllm-ascend-0.30.0-mtp5.json",
            "0.1.31-native-full-comparison.json",
            "0.1.31.json",
            "0.1.34-full-accuracy.json",
        )
    )
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def report(version, rec, reference):
    lines = [f"## {version}　{rec['status']}", ""]
    if rec.get("positions"):
        lines.append(f"同前缀通过 {rec['positions']:,} 个位置。")
    if rec.get("correct") is not None:
        lines.append(f"GSM8K 答对 {rec['correct']}/1319，尚不能作出完整精度判定。")
    if rec.get("route"):
        lines.append(f"候选路径为 {rec['route']}，以下结果只属于本次运行。")
    if "quality" in rec:
        q = rec["quality"]
        lines.append(
            f"GSM8K 答对 {q['correct']}/1319，LongBench {q['macro']:.4f} 分。"
            f"相对原生变化 {q['delta_gsm_pp']:+.4f} 个百分点、{q['delta_lb_points']:+.4f} 分。"
        )
    if rec.get("reuse"):
        lines.append(f"沿用 {rec['reuse']['source']} 的全量精度。")
    if "cases" in rec:
        lines.extend(
            [
                "",
                f"与 {reference} 比较。首 token 时延用毫秒，后续时延用毫秒/token。",
                "",
                "|场景|输出 token/s|原生倍率|相对最佳吞吐变化|TTFT|TPOT|P95 TTFT|P95 TPOT|",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k in CASES:
            v = rec["cases"][k]
            x = v["metrics"]
            times = "|".join(f"{x[t]:.2f}" for t in TIMES)
            lines.append(
                f"|{k}|{x['tok_s']:.2f}|{v['native_x']:.3f}×|{v['gain_vs_best']:+.2%}|{times}|"
            )
        if rec["guards"]:
            lines += ["", "未通过的检查为 " + "、".join(rec["guards"]) + "。"]
        if rec["latency_regressions"]:
            slower = {}
            for item in rec["latency_regressions"]:
                key, metric = item.split(": ")
                slower.setdefault(key, []).append(metric.removesuffix("_ms").upper())
            lines += [
                "",
                "高于当前最佳的时延指标为 "
                + "，".join(f"{k} {'、'.join(metrics)}" for k, metrics in slower.items())
                + "。",
            ]
    return "\n".join(lines + ["", rec["next"], ""])


def init(args):
    require(args.attempts >= 2 and args.rounds > 0, "reserve at least one confirmation")
    plan = {
        k: str(getattr(args, k).resolve()) if getattr(args, k) else None
        for k in ("model", "inputs", "data", "dspark")
    }
    plan.update(attempts=args.attempts, rounds=args.rounds, protocol=protocol())
    preflight(plan)
    args.session.mkdir(mode=0o700, parents=True)
    save(args.session / "plan.json", plan)
    save(
        args.session / "state.json",
        {
            "plan_sha": digest(args.session / "plan.json"),
            "best": MTP,
            "metrics": archive(MTP),
            "pending": None,
            "attempts": 0,
        },
    )
    print(args.session / "plan.json")


def advance(state, name, result, confirm):
    """Only a second complete pass against the unchanged incumbent can replace it."""
    if confirm:
        require(state["pending"] is not None, "no eligible trial")
        state["pending"] = None
        if result["status"] == "eligible":
            state["metrics"] = {k: v["metrics"] for k, v in result["cases"].items()}
            state["best"] = name
            result.update(status="confirmed", next="保留本次复测的快照，作为后续比较对象")
        else:
            result["next"] = "复测未通过，保留原最佳版本。" + result["next"]
    elif result["status"] == "eligible":
        state["pending"] = name


def run_round(args, runner=execute):
    root = args.session.resolve()
    plan, state = read(root / "plan.json"), read(root / "state.json")
    require(
        digest(root / "plan.json") == state["plan_sha"] and plan["protocol"] == protocol(),
        "plan, benchmark, baseline or controller changed",
    )
    confirm = args.action == "confirm"
    require(bool(state["pending"]) == confirm, "confirm the pending trial or start a new trial")
    require(
        state["attempts"] + (1 if confirm else 2) <= plan["attempts"],
        "not enough attempts including confirmation",
    )
    if confirm:
        original = root / state["pending"]
        proposal = read(original / "proposal.json")
        require(digest(original / "proposal.json") == state["pending_sha"], "trial changed")
        wheel = original / proposal["wheel"]
    else:
        wheel = args.wheel.resolve()
        require(wheel.suffix == ".whl" and args.hypothesis.strip(), "expected wheel and hypothesis")
        proposal = {
            "wheel": wheel.name,
            "checks": read(args.checks),
            "hypothesis": args.hypothesis,
            "trace_sha256": digest(args.trace),
            "parent": state["best"],
        }
        hit = read(args.trace)
        require(
            hit["wheel_sha256"] == proposal["checks"]["wheel_sha256"]
            and hit["case"] in CASES
            and type(hit["hits"]) is int
            and hit["hits"] > 0
            and hit["profile"] == ("dspark" if plan["dspark"] else "mtp")
            and isinstance(hit["probe"], str)
            and hit["probe"].strip(),
            "missing or mismatched candidate hit evidence",
        )
    require(proposal["parent"] == state["best"], "stale trial")
    check_artifact(wheel, proposal["checks"])
    name = f"{state['attempts'] + 1:03}-{args.action}"
    folder = root / name
    folder.mkdir(mode=0o700)
    if not confirm:
        shutil.copyfile(wheel, folder / wheel.name)
        shutil.copyfile(args.trace, folder / "hit.json")
        wheel = folder / wheel.name
    save(folder / "proposal.json", proposal)
    state["attempts"] += 1
    state["active"] = name
    save(root / "state.json", state)
    start = time.monotonic()
    try:
        evidence = (original if confirm else folder) / "hit.json"
        require(digest(evidence) == proposal["trace_sha256"], "hit log changed")
        result = runner(plan, folder, wheel, proposal["checks"], state["metrics"])
        require(
            plan["protocol"] == protocol()
            and digest(root / "plan.json") == state["plan_sha"]
            and digest(evidence) == proposal["trace_sha256"],
            "evaluation protocol or trace changed during execution",
        )
        check_artifact(wheel, proposal["checks"])
        advance(state, name, result, confirm)
        if state["pending"]:
            state["pending_sha"] = digest(folder / "proposal.json")
        if confirm:
            result["source_trial"] = original.name
    except BaseException as error:
        save(folder / "failure.json", {"error": str(error), "seconds": time.monotonic() - start})
        state.update(active=None, last=name)
        save(root / "state.json", state)
        raise
    result.update(
        parent=proposal["parent"],
        best=state["best"],
        elapsed_s=time.monotonic() - start,
        wheel_sha256=proposal["checks"]["wheel_sha256"],
    )
    save(folder / "decision.json", result)
    summary = proposal["hypothesis"] + "\n\n" + report(name, result, proposal["parent"])
    (folder / "report.md").write_text(summary, encoding="utf-8")
    state.update(active=None, last=name)
    save(root / "state.json", state)
    print(summary)
    return result["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    replay_cmd = commands.add_parser(
        "replay", help="audit saved results without starting a service"
    )
    replay_cmd.add_argument("--out", type=Path)
    for action in ("init", "trial", "confirm", "status", "abandon"):
        sub = commands.add_parser(action)
        sub.add_argument("session", type=Path)
        if action == "init":
            for attr in ("model", "inputs", "data", "dspark"):
                sub.add_argument("--" + attr, type=Path, required=attr != "dspark")
            sub.add_argument("--attempts", type=int, required=True)
            sub.add_argument("--rounds", type=int, default=2)
        elif action == "trial":
            for attr in ("wheel", "checks", "trace"):
                sub.add_argument("--" + attr, type=Path, required=True)
            sub.add_argument("--hypothesis", required=True)
        elif action == "abandon":
            sub.add_argument("--reason", required=True)
    args = parser.parse_args()
    if args.action == "replay":
        from .measurements import rows
        from .report import overview

        data = replay()
        data["device_measurements"] = list(rows())
        text = "# QwenInfer RSI 历史回放\n\n固定参照为 0.1.31 MTP。分版判决保留主测首轮结果，另列重复测量，不能据此自动晋级。\n\n"
        text += "\n".join(overview()).replace("(results/rsi-910b4.csv)", "(rsi-910b4.csv)") + "\n"
        text += "\n".join(report(v, x, MTP) for v, x in data["records"].items())
        if args.out:
            from .measurements import export

            args.out.mkdir(parents=True, exist_ok=True)
            export(args.out / "rsi-910b4.csv")
            save(args.out / "replay.json", data)
            (args.out / "report.md").write_text(text, encoding="utf-8")
        print(text)
    elif args.action == "init":
        init(args)
    elif args.action == "status":
        state = read(args.session / "state.json")
        print({k: v for k, v in state.items() if k != "metrics"})
        if state.get("last"):
            folder = args.session / state["last"]
            for item in ("abandoned.json", "report.md", "failure.json"):
                if (folder / item).is_file():
                    print((folder / item).read_text(encoding="utf-8"))
                    break
    else:
        if not sys.platform.startswith("linux"):
            parser.error("device trials require Linux on the 910B4 host")
        import fcntl

        with (args.session / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == "abandon":
                state = read(args.session / "state.json")
                require(state.get("active") or state["pending"], "no unfinished attempt")
                name = state.get("active") or state["pending"]
                require(args.reason.strip(), "missing reason")
                save(args.session / name / "abandoned.json", {"reason": args.reason})
                state.update(active=None, pending=None, last=name)
                save(args.session / "state.json", state)
                return 0
            require(
                not read(args.session / "state.json").get("active"),
                "interrupted run: inspect its logs before restarting",
            )
            status = run_round(args)
            return 0 if status in ("eligible", "confirmed") else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

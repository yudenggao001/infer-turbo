"""Linux/910B4 execution. Keep the trusted client out of the wheel's import path."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from qwen_engine.bench import CASES, read_inputs, require

from .policy import (
    CONFIG,
    FULL,
    NATIVE,
    RESULTS,
    ROOT,
    check_prefix,
    decide,
    digest,
    fresh_case,
    quality,
    read,
    save,
)


def preflight(plan):
    model, inputs, data = (Path(plan[k]) for k in ("model", "inputs", "data"))
    hashes = read(RESULTS / "0.1.34-full-accuracy.json")["checkpoints"]
    for name, field in (
        ("config.json", "target_config_sha256"),
        ("quant_model_weights.safetensors.index.json", "target_index_sha256"),
        ("tokenizer.json", "tokenizer_sha256"),
    ):
        require(digest(model / name) == hashes[field], f"wrong checkpoint: {name}")
    if plan["dspark"]:
        draft = Path(plan["dspark"])
        for name, field in (
            ("config.json", "draft_config_sha256"),
            ("model.safetensors", "draft_sha256"),
        ):
            require(digest(draft / name) == hashes[field], f"wrong draft: {name}")
    expected = dict(FULL["native"]["longbench_v1"]["sha256"])
    expected["test.jsonl"] = FULL["native"]["gsm8k"]["data_sha256"]
    for name, value in expected.items():
        require(digest(data / name) == value, f"wrong evaluation file: {name}")
    ids = {}
    for k in CASES:
        sha, rows = read_inputs(inputs, k)
        require(sha == NATIVE[k]["data_sha256"], f"{k}: unexpected workload")
        ids[k] = [r["id"] for r in rows]
    return ids


def check_artifact(wheel, audit):
    require(audit["wheel_sha256"] == digest(wheel), "prefix check belongs to another wheel")
    require(audit["engine_commit"], "missing source revision")
    return check_prefix(audit["same_prefix"])


def command(args, log, cwd, env, timeout):
    with log.open("xb") as f:
        subprocess.run(
            [sys.executable, *args],
            cwd=cwd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=timeout,
        )


@contextmanager
def server(plan, target, folder, case, label):
    # A unique name prevents accidentally measuring an existing service on the same port.
    name = "qi-" + uuid.uuid4().hex
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, PYTHONPATH=str(target), PYTHONNOUSERSITE="1")
    cmd = [
        sys.executable,
        "-m",
        "qwen_engine.ascend",
        "--profile",
        case,
        "--model",
        plan["model"],
        "--name",
        name,
        "--port",
        str(port),
    ]
    if plan["dspark"]:
        cmd += ["--dspark", plan["dspark"]]
    with (folder / (label + ".server.log")).open("xb") as stream:
        proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=target,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            start = time.monotonic()
            while True:
                require(proc.poll() is None, f"{label}: server exited, check server log")
                if time.monotonic() - start > 900:
                    raise TimeoutError(f"{label}: startup timed out")
                try:
                    with urlopen(url + "/v1/models", timeout=3) as reply:
                        require(json.load(reply)["data"][0]["id"] == name, "wrong server")
                    break
                except (URLError, TimeoutError, ConnectionError):
                    time.sleep(1)
            yield dict(
                os.environ,
                URL=url,
                SERVED_NAME=name,
                WORKERS="8",
                FROZEN=str(Path(plan["inputs"]) / "gsm8k64.jsonl"),
                TOKENIZER=str(Path(plan["model"]) / "tokenizer.json"),
                PYTHONPATH=str(ROOT),
            )
            require(proc.poll() is None, "server exited during measurement")
        finally:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=45)
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)


def execute(plan, folder, wheel, audit, best):
    count = check_artifact(wheel, audit)
    ids = preflight(plan)
    target = folder / "runtime"
    command(
        ["-m", "pip", "install", "--no-deps", "--no-index", "--target", str(target), str(wheel)],
        folder / "install.log",
        folder,
        os.environ,
        600,
    )
    require(digest(wheel) == audit["wheel_sha256"], "wheel changed during install")
    bundle = target / "qwen_engine/_ascend"
    profile = "dspark" if plan["dspark"] else "mtp"
    cfg = read(bundle / f"{profile}.json")
    require(
        cfg["hardware"] == "910B4"
        and cfg["model"] == CONFIG["checkpoint"]
        and cfg["tp"] == 4
        and set(cfg["scenarios"]) == set(CASES),
        "wrong profile",
    )
    save(folder / "profile.json", cfg)
    routes = {}
    for key, spec in cfg["scenarios"].items():
        env = spec["env"]
        if profile == "dspark" and env.get("QWEN_DSPARK_ROUTE", "0") != "0":
            routes[key] = "dynamic"
        elif profile == "dspark" and int(env.get("QWEN_DSPARK_LEAD", "0")) > 0:
            routes[key] = "calibrated"
        else:
            routes[key] = profile
    for mode, case in (("gsm", "S3"), ("lb", "S4")):
        work = folder / mode
        work.mkdir()
        files = ["test.jsonl"] if mode == "gsm" else FULL["native"]["longbench_v1"]["sha256"]
        for name in files:
            (work / name).symlink_to(Path(plan["data"]) / name)
        with server(plan, target, folder, case, mode) as env:
            command(
                [str(ROOT / "tools/evaluation/predict.py"), mode],
                work / "predict.log",
                work,
                env,
                28800,
            )
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(Path(plan["data"]) / "metricsdeps")])
        command(
            [str(ROOT / "tools/evaluation/score.py"), mode], work / "score.log", work, env, 3600
        )
    acc = quality(read(folder / "gsm/gsm.summary.json"), read(folder / "lb/lb.summary.json"))
    save(folder / "accuracy.json", acc)

    def measure():
        metrics = {}
        for case in CASES:
            dest = folder / (case + ".json")
            with server(plan, target, folder, case, case) as env:
                command(
                    [
                        "-m",
                        "qwen_engine.bench",
                        "run",
                        "--inputs",
                        plan["inputs"],
                        "--url",
                        env["URL"],
                        "--model",
                        env["SERVED_NAME"],
                        "--hardware",
                        "910B4",
                        "--tp",
                        "4",
                        "--checkpoint",
                        CONFIG["checkpoint"],
                        "--tokenizer",
                        plan["model"],
                        "--rounds",
                        str(plan["rounds"]),
                        "--cases",
                        case,
                        "--output",
                        str(dest),
                    ],
                    folder / (case + ".client.log"),
                    ROOT,
                    env,
                    14400,
                )
            raw = read(dest)
            require(raw["config"]["model"] == env["SERVED_NAME"], "server identity mismatch")
            # The randomized alias is for routing only. The checkpoint and tokenizer stay fixed.
            raw["config"]["model"] = CONFIG["model"]
            metrics[case] = fresh_case(
                case, raw, ids[case], digest(ROOT / "qwen_engine/bench.py"), plan["rounds"]
            )
        return metrics

    result = decide(acc, measure, best, profile)
    description = ", ".join(f"{k} {routes[k]}" for k in CASES)
    return dict(result, positions=count, route=description)

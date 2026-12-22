import hashlib
import io
import json
import threading
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from qwen_engine import bench


def stream(ids, prompt_len, reason, text="", done=True):
    # Exercise multi-token speculative chunks and empty metadata events.
    events = [
        {"choices": [{"text": "", "token_ids": []}]},
        {"choices": [{"token_ids": ids[:1]}]},
        {"choices": [{"token_ids": ids[1:], "text": text, "finish_reason": reason}]},
        {"choices": [], "usage": {"prompt_tokens": prompt_len, "completion_tokens": len(ids)}},
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return (body + ("data: [DONE]\n\n" if done else "")).encode()


def test_http_round(tmp_path, monkeypatch):
    calls = []

    class Server(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            if self.path == "/reset_prefix_cache":
                data = b'{"success":true}'
            else:
                warm = body["ignore_eos"]
                ids = list(range(64 if warm else 3))
                data = stream(ids, len(body["prompt"]), "length" if warm else "stop", "#### 42")
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    monkeypatch.setitem(bench.CASES, "S3", bench.Case("gsm8k64", 2, 2, None, None))
    rows = [
        {
            "id": str(i),
            "prompt": [1, i],
            "max_tokens": 2048,
            "ignore_eos": False,
            "reference_answer": "reason\n#### 42",
        }
        for i in range(2)
    ]
    (tmp_path / "gsm8k64.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    output = tmp_path / "candidate.json"
    with ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            assert (
                bench.main(
                    [
                        "run",
                        "--url",
                        f"http://127.0.0.1:{server.server_port}",
                        "--inputs",
                        str(tmp_path),
                        "--model",
                        "qwen",
                        "--hardware",
                        "cpu",
                        "--checkpoint",
                        "tiny",
                        "--tp",
                        "1",
                        "--cases",
                        "S3",
                        "--rounds",
                        "1",
                        "--output",
                        str(output),
                    ]
                )
                == 0
            )
        finally:
            server.shutdown()
            thread.join()
    assert [path for path, _ in calls] == ["/v1/completions"] * 2 + ["/reset_prefix_cache"] + [
        "/v1/completions"
    ] * 2
    assert [body.get("max_tokens") for _, body in calls] == [64, 64, None, 2048, 2048]
    assert calls[-1][1]["return_token_ids"] and calls[-1][1]["stream_options"]["include_usage"]
    result = json.loads(output.read_text(encoding="utf-8"))["cases"]["S3"]
    assert result["summary"]["output_tokens"] == 6
    assert result["summary"]["quality_pct"] == 100
    assert [s["id"] for s in result["rounds"][0]["samples"]] == ["0", "1"]
    assert bench.main(["compare", str(output), str(output)]) == 1


@pytest.mark.parametrize(
    "bad_response",
    [
        stream([1, 2], 1, "stop"),
        stream([1], 1, "length"),
        stream([1, 2], 2, "length"),
        stream([1, 2], 1, "length", done=False),
        stream([1, -1], 1, "length"),
    ],
)
def test_reject_malformed_or_truncated_response(monkeypatch, bad_response):
    monkeypatch.setattr(bench, "post", lambda *_: nullcontext(io.BytesIO(bad_response)))
    with pytest.raises(ValueError):
        bench.request(
            "http://test", "qwen", {"id": 0, "prompt": [0], "max_tokens": 2, "ignore_eos": True}
        )


def test_s5_uses_first_eight_and_rejects_length_changes(tmp_path):
    path = tmp_path / "synthetic_20k300.jsonl"
    rows = [
        {"id": str(i), "prompt": [i] * 20480, "max_tokens": 300, "ignore_eos": True}
        for i in range(9)
    ]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    _, selected = bench.read_inputs(tmp_path, "S5")
    assert selected == rows[:8]
    rows[0]["prompt"].pop()
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with pytest.raises(ValueError, match="lengths"):
        bench.read_inputs(tmp_path, "S5")


def report(wall):
    result = {"config": {"hardware": "910B4", "tp": 4, "rounds": 1}, "cases": {}}
    for name, case in bench.CASES.items():
        samples = [
            {
                "id": i,
                "output_tokens": case.output_len or 4,
                "finish": "length" if case.output_len else "stop",
                "ttft_ms": i,
                "last_ms": i + 3,
                "repetitive": False,
                "score": 1.0,
                "output_sha256": "sample",
            }
            for i in range(case.requests)
        ]
        result["cases"][name] = {
            "data_sha256": "input",
            "rounds": [{"wall_s": wall, "samples": samples}],
        }
    return result


def test_pooled_metrics():
    case = report(1)["cases"]["S3"]["rounds"][0]
    case["samples"][0].update(output_tokens=1, last_ms=0)
    summary = bench.summarize("S3", [case, dict(case, wall_s=3)])
    assert summary["tok_s"] == (64 * 4 - 3) / 2
    assert summary["p95_ttft_ms"] == 60
    assert summary["tpot_ms"] == summary["p95_tpot_ms"] == 1


def test_separate_throughput_and_quality_gates():
    left, right = report(10), report(5)
    assert bench.compare(left, right)["all_910b4_pass"]
    right["cases"]["S5"]["rounds"][0]["wall_s"] += 0.001
    assert not bench.compare(left, right)["selected_pass"]
    right = report(5)
    right["cases"]["S3"]["rounds"][0]["samples"][0]["score"] = 0
    result = bench.compare(left, right)
    assert result["cases"]["S3"]["throughput_2x"] and not result["selected_pass"]
    for side in (left, right):
        del side["cases"]["S3"]
    result = bench.compare(left, right)
    assert result["selected_pass"] and not result["all_910b4_pass"]


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["config"].update(tp=8),
        lambda r: r["cases"]["S1"].update(data_sha256="other"),
        lambda r: r["cases"]["S2"]["rounds"][0]["samples"].pop(),
        lambda r: r["cases"]["S4"]["rounds"][0]["samples"].reverse(),
        lambda r: r["cases"]["S5"]["rounds"][0]["samples"][0].update(output_tokens=299),
    ],
)
def test_reject_unfair_comparison(change):
    left, right = report(10), report(5)
    change(right)
    with pytest.raises(ValueError):
        bench.compare(left, right)


def test_scoring():
    assert bench.answer("#### 1\n#### $1,123.00") == 1123
    assert bench.answer("1123") is None
    assert bench.longbench_score("passage_count", "3 4 4", "4") == 2 / 3
    assert bench.longbench_score("hotpotqa", "The capital city", "city") == 2 / 3
    assert bench.longbench_score("gov_report", "one two three", "three two one") == 1 / 3
    assert bench.longbench_score("lcc", "x = 1\n# note", "x = 1") == 1
    assert bench.longbench_score("trec", "Person.\nextra", "person") == 1


def test_archived_v2_is_reference_only(tmp_path, monkeypatch):
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(value).encode())
        return hashlib.sha256(path.read_bytes()).hexdigest()

    monkeypatch.setattr(bench, "CASES", {"S5": bench.Case("data", 1, 1, 2, 3)})
    digest = write(
        tmp_path / "data.jsonl", {"id": 0, "prompt": [1, 2], "max_tokens": 3, "ignore_eos": True}
    )
    client = write(tmp_path / "frozen/bench.py", "unused")
    suite = write(tmp_path / "frozen/runs/v2/suite.json", {})
    workers = [{"rank": i, "runner": "a.v2.runner", "loaded": {}} for i in range(4)]
    for idx in (1, 2):
        arm = tmp_path / f"off{idx}"
        write(arm / "status", 0)
        write(arm / "startup-paths.json", {"results": workers})
        command = write(
            arm / "command.json",
            [
                "--quantization",
                "ascend",
                "--speculative-config",
                '{"method":"mtp","num_speculative_tokens":5}',
                "--compilation-config",
                '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
            ],
        )
        write(
            arm / "S5/summary.json",
            {
                "valid": True,
                "checks": {"complete": True},
                "round": idx,
                "ok": 1,
                "formal_requests_started": 1,
                "case": {"concurrency": 1, "dataset": "data"},
                "seed": 42,
                "temperature": 0,
                "model": "qwen36",
                "kv_allocation": {"tp": 4},
                "cache_policy": "reset_after_warmup_before_each_round",
                "counters": {"vllm:num_preemptions_total": 0},
                "selected_ids": [0],
                "data_sha256": digest,
                "client_sha256": client,
                "suite_sha256": suite,
                "server_command_sha256": command,
                "total_output_tokens": 3,
                "wall_s": idx * 2,
            },
        )
        write(
            arm / "S5/responses.jsonl",
            {
                "warmup": False,
                "source_id": 0,
                "status": "OK",
                "done": True,
                "ignore_eos": True,
                "input_tokens": 2,
                "max_tokens": 3,
                "usage": {"prompt_tokens": 2, "completion_tokens": 3},
                "finish_reason": "length",
                "output_ids": [3, 4, 5],
                "output_text": "test",
                "ttft_s": 0.2,
                "last_token_s": 1,
            },
        )
    trial = report(1)
    trial["config"]["checkpoint"] = "Qwen3.6-27B-W8A8"
    trial["cases"]["S5"]["data_sha256"] = digest
    result = bench.history(tmp_path, tmp_path, trial)
    assert result["mode"] == "historical_reference_only" and "selected_pass" not in result
    assert result["cases"]["S5"]["speedup_vs_history"] == 3
    trial["cases"]["S5"]["data_sha256"] = "wrong"
    with pytest.raises(ValueError, match="inputs differ"):
        bench.history(tmp_path, tmp_path, trial)
    workers[0]["loaded"] = {"infer_turbo": True}
    write(tmp_path / "off2/startup-paths.json", {"results": workers})
    with pytest.raises(ValueError, match="unmodified"):
        bench.history(tmp_path, tmp_path)

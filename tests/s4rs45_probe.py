"""Measure real S4 HTTP prefill waves without adding a device fence.

Use the .27 or refill38 service settings, QWEN_HTTP_TRACE_REQUESTS=24 and
QWEN_S4RS45_OUT=/work/name. Replace -m qwen_engine by -m tests.s4rs45_probe.
Report with --report /work/name --trace /work/http.jsonl. The report uses only
the standard library. Keep the four per-rank files private.
"""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from time import monotonic_ns
from unittest.mock import patch

PEAKS = ("active_bytes.all.peak", "reserved_bytes.all.peak")
RETRY = "num_alloc_retries"
STAGES = ("gdn_ms", "fia_ms", "mlp_ms")


def memory(npu):
    get = getattr(npu, "memory_stats", None)
    if get is None:
        get = getattr(getattr(npu, "memory", None), "memory_stats", None)
    try:
        stats = get() if callable(get) else {}
    except (RuntimeError, NotImplementedError):
        stats = {}
    return {k: stats.get(k) for k in (RETRY, *PEAKS)}


def difference(before, after):
    if before is None or after is None:
        return None
    if after < before:
        raise ValueError("Allocator counter went backwards")
    return after - before


def wave_metrics(marks, start, end, widths, kinds):
    """Main-stream intervals including launches. Side-stream time is not added.

    Every initial attention has a submit marker. Subsequent consumers, including
    the final join, have two markers around take(). A lane's last interval ends
    at the next lane's take, or at the beginning of the join.
    """
    if len(widths) not in (2, 3) or not kinds:
        raise ValueError("Expected two or three ordinary prefill lanes")
    lanes = [
        {"rows": w, "gdn_ms": 0.0, "fia_ms": 0.0, "mlp_ms": 0.0, "wait_ms": 0.0, "max_wait_ms": 0.0}
        for w in widths
    ]
    marks = iter(marks)

    def read(kind, i):
        mark = next(marks, None)
        if mark is None or mark[:2] != (kind, i):
            raise ValueError("Unexpected RS wave or missing marker")
        return mark[2:]

    prev, host = start
    longest = 0.0
    for i, lane in enumerate(lanes):
        dev, now = read("first", i)
        lane[kinds[0]] += dev - prev
        longest = max(longest, now - host)
        prev, host = dev, now
    last = None
    gap = join_wait = 0.0
    waits = 0
    for stage in range(1, 2 * len(kinds) + 1):
        joining = stage == 2 * len(kinds)
        for i, lane in enumerate(lanes):
            before, now = read("take", i)
            if last is None:
                gap += before - prev
            else:
                previous, name = last
                previous[name] += before - prev
            longest = max(longest, now - host)
            prev, host = read("ready", i)
            wait = prev - before
            lane["wait_ms"] += wait
            lane["max_wait_ms"] = max(lane["max_wait_ms"], wait)
            waits += 1
            if joining:
                join_wait += wait
                last = None
            else:
                last = lane, ("mlp_ms" if stage % 2 else kinds[stage // 2])
    if next(marks, None) is not None:
        raise ValueError("Extra RS markers")
    result = {k: sum(x[k] for x in lanes) for k in (*STAGES, "wait_ms")}
    result.update(
        lanes=lanes,
        take_count=waits,
        join_wait_ms=join_wait,
        between_ms=gap,
        join_ms=end - prev,
        max_submit_ms=longest,
    )
    return result


class Sample:
    def __init__(self, probe, sizes):
        self.p = probe
        prior = probe.seen % (probe.warm + probe.requests)
        boundary = probe.warm if prior < probe.warm else probe.warm + probe.requests
        if prior + len(sizes) > boundary:
            raise ValueError("Prefill crosses a warm-up or HTTP round boundary")
        self.info = {
            "rank": probe.rank,
            "seq": probe.seq,
            "round": probe.seen // (probe.warm + probe.requests) + 1,
            "warm": prior < probe.warm,
            "sizes": sizes,
            "mode": probe.mode,
        }
        probe.seen += len(sizes)
        self.edges = {}
        self.marks = []
        self.widths = []
        self.memory_before = memory(probe.npu)
        self.resolved = False

    def mark(self, key):
        if key in self.edges:
            raise ValueError(f"Duplicate stage {key}")
        # Last two edges survive a consecutive prefill reusing the shared pool.
        event = self.p.event() if key in ("post", "end") else self.p.edges[key]
        host = monotonic_ns()
        event.record(self.p.stream)
        self.edges[key] = host, event

    def lane(self, label, half):
        if self.p.mode != "lanes":
            return
        event = self.p.pool[len(self.marks)]
        host = monotonic_ns()
        event.record(self.p.stream)
        self.marks.append((label, half._probe_lane, host, event))

    def resolve(self):
        t0 = monotonic_ns()
        if self.widths and sum(self.widths) != sum(self.info["sizes"]):
            raise ValueError("Unaccounted RS input")
        host, start = self.edges["start"]
        dev = {
            k: start.elapsed_time(e)
            for k, (_, e) in self.edges.items()
            if k not in ("start", "end")
        }
        cpu = {k: (t - host) / 1e6 for k, (t, _) in self.edges.items()}
        if not self.widths:
            if "rs" in dev:
                raise ValueError("Missing RS parts")
            # Warm-up or short, unpaired prompts may use ordinary prefill.
            for values in dev, cpu:
                values.update(rs=values["head"], rs_end=values["head"], parts=values["head"])
        self.info.update(
            start_ns=host,
            end_ns=self.edges["end"][0],
            host_ms=cpu["end"],
            host_rs_submit_ms=cpu["rs_end"] - cpu["rs"],
            host_draft_submit_ms=cpu["post"] - cpu["draft"],
            host_post_ms=cpu["end"] - cpu["post"],
            setup_ms=dev["rs"] if self.widths else 0.0,
            non_rs_ms=0.0 if self.widths else dev["head"],
            parts_ms=dev["parts"] - dev["rs"],
            rs_ms=dev["rs_end"] - dev["rs"],
            head_ms=dev["draft"] - dev["rs_end"],
            draft_ms=dev["post"] - dev["draft"],
            through_draft_ms=dev["post"],
            widths=self.widths,
        )
        if self.p.mode == "lanes" and self.widths:
            marks = (
                (key, n, start.elapsed_time(e), (t - host) / 1e6) for key, n, t, e in self.marks
            )
            self.info.update(
                wave_metrics(
                    marks,
                    (dev["parts"], cpu["parts"]),
                    dev["rs_end"],
                    self.widths,
                    self.p.kinds,
                )
            )
        self.info["resolve_ms"] = (monotonic_ns() - t0) / 1e6
        self.resolved = True

    def finish(self):
        if not self.resolved:
            self.resolve()
        post = self.edges["post"][1].elapsed_time(self.edges["end"][1])
        self.info.update(post_ms=post, device_ms=self.info["through_draft_ms"] + post)
        self.p.output.write(json.dumps(self.info, separators=(",", ":"), allow_nan=False) + "\n")
        self.p.output.flush()


class Probe:
    def __init__(self, model, npu, output, mode, warm, requests):
        if not (
            mode in ("lanes", "coarse")
            and warm >= 0
            and requests > 0
            and model.tp == 4
            and model.rs_prefill == "1"
            and not model.rs_last
            and not model.lookup
            and not model.expand
            and model.mtp_steps == 7
            and model.rs_order == "wave"
            and len(model.cfg.layer_types) == 64
        ):
            raise ValueError("Use the S4 TP4 MTP7 wave configuration and lanes or coarse")
        self.rank, self.npu, self.output = model.rank, npu, output
        self.mode, self.warm, self.requests = mode, warm, requests
        self.current = None
        self.pending = []
        self.seen = self.seq = 0
        self.kinds = [
            "fia_ms" if k == "full_attention" else "gdn_ms" for k in model.cfg.layer_types
        ]
        self.stream = npu.current_stream()
        self.event = lambda: npu.Event(enable_timing=True)
        self.edges = {k: self.event() for k in ("start", "rs", "parts", "rs_end", "head", "draft")}
        count = 3 * (1 + 4 * len(self.kinds))
        self.pool = [self.event() for _ in range(count)] if mode == "lanes" else []

    def install(self, stack, runner, rs):
        prefill, decode = runner.prefill, runner.decode
        forward, build, propose = rs.forward, rs._parts, runner.model.propose
        top1 = runner.model.top1
        submit, take = rs._Half.submit, rs._Half.take

        def wrap_prefill(rows, ids, starts, next_ids=None, *, lengths=None):
            if next_ids is not None or any(starts):
                raise ValueError("This probe requires unchunked S4 requests")
            if self.pending and not self.pending[-1].resolved:
                # Existing token.tolist() at the end of prefill covers all
                # stages through post. The end event is read at the next decode.
                self.pending[-1].resolve()
            self.seq += 1
            sizes = list(lengths) if lengths is not None else [ids.size(1)] * len(rows)
            sample = self.current = Sample(self, sizes)
            try:
                sample.mark("start")
                out = prefill(rows, ids, starts, lengths=lengths)
                sample.mark("end")
                finish = memory(self.npu)
                before = sample.memory_before
                sample.info.update(
                    memory_start=before,
                    memory_end=finish,
                    num_alloc_retries_delta=difference(before[RETRY], finish[RETRY]),
                )
                self.pending.append(sample)
                return out
            finally:
                self.current = None

        def wrap_decode(*args, **kwargs):
            out = decode(*args, **kwargs)
            # The verification packet was already copied to host on every rank.
            for sample in self.pending:
                sample.finish()
            self.pending.clear()
            return out

        def wrap_forward(*args, **kwargs):
            if self.current is None:
                return forward(*args, **kwargs)
            self.current.mark("rs")
            out = forward(*args, **kwargs)
            self.current.mark("rs_end")
            return out

        def parts(*args, **kwargs):
            dim, halves = build(*args, **kwargs)
            if self.current is not None:
                if len(halves) not in (2, 3):
                    raise ValueError("Expected a two- or three-way RS split")
                for i, h in enumerate(halves):
                    h._probe_lane = i
                    self.current.widths.append(h.batch.ids.numel())
                self.current.mark("parts")
            return dim, halves

        def wrap_submit(h, *args, **kwargs):
            first = h.pending is None
            out = submit(h, *args, **kwargs)
            if self.current is not None and first:
                self.current.lane("first", h)
            return out

        def wrap_take(h):
            if self.current is None:
                return take(h)
            self.current.lane("take", h)
            out = take(h)
            self.current.lane("ready", h)
            return out

        def wrap_propose(*args, **kwargs):
            if self.current is None:
                return propose(*args, **kwargs)
            self.current.mark("draft")
            out = propose(*args, **kwargs)
            self.current.mark("post")
            return out

        def wrap_top1(h, *, proposal=False):
            if self.current is not None and not proposal:
                self.current.mark("head")
            return top1(h, proposal=proposal)

        for obj, name, fn in (
            (runner, "prefill", wrap_prefill),
            (runner, "decode", wrap_decode),
            (runner.model, "propose", wrap_propose),
            (runner.model, "top1", wrap_top1),
            (rs, "forward", wrap_forward),
            (rs, "_parts", parts),
        ):
            stack.enter_context(patch.object(obj, name, fn))
        if self.mode == "lanes":
            stack.enter_context(patch.object(rs._Half, "submit", wrap_submit))
            stack.enter_context(patch.object(rs._Half, "take", wrap_take))


def _open_private(path):
    return open(path, "x", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600))


def launch():
    import torch

    from qwen_engine import cli, rs_prefill, server

    prefix = os.environ["QWEN_S4RS45_OUT"]
    mode = os.getenv("QWEN_S4RS45_MODE", "lanes")
    warm = int(os.getenv("QWEN_S4RS45_WARM", "8"))
    requests = int(os.getenv("QWEN_HTTP_TRACE_REQUESTS", "24"))
    serve = server.serve

    def observed(runner, tokenizer, args):
        m = runner.model
        with ExitStack() as stack:
            path = Path(f"{prefix}.rank{m.rank}.jsonl")
            sink = _open_private(path)
            probe = Probe(m, torch.npu, stack.enter_context(sink), mode, warm, requests)
            probe.install(stack, runner, rs_prefill)
            return serve(runner, tokenizer, args)

    with patch.object(server, "serve", observed):
        cli.main()


METRICS = (
    "device_ms",
    "host_ms",
    "host_rs_submit_ms",
    "host_draft_submit_ms",
    "host_post_ms",
    "setup_ms",
    "non_rs_ms",
    "parts_ms",
    "rs_ms",
    "head_ms",
    "draft_ms",
    "post_ms",
    "wait_ms",
    "join_wait_ms",
    "join_ms",
    "between_ms",
    *STAGES,
    "resolve_ms",
)


def read(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def aggregate(records):
    """Group on the same rank throughout. A missing counter remains unknown."""
    start, end = records[0]["memory_start"], records[-1]["memory_end"]
    retries = [x["num_alloc_retries_delta"] for x in records]
    return {
        "rank": records[0]["rank"],
        "sum_ms": {
            k: sum(x.get(k, 0) for x in records) for k in METRICS if any(k in x for x in records)
        },
        "max_submit_ms": max(
            (x["max_submit_ms"] for x in records if "max_submit_ms" in x), default=None
        ),
        "memory_start": start,
        "memory_end": end,
        "num_alloc_retries_delta": sum(retries) if None not in retries else None,
        "retries_including_intervening_decodes": difference(start[RETRY], end[RETRY]),
    }


def summarize(group, dispatch):
    slowest = max(group, key=lambda s: s["device_ms"])
    starts = [x["start_ns"] for x in group]
    ends = [x["end_ns"] for x in group]
    return {
        "seq": slowest["seq"],
        "rows": len(slowest["sizes"]),
        "tokens": sum(slowest["sizes"]),
        "widths": slowest["widths"],
        "device_ms": [x["device_ms"] for x in group],
        "host_ms": [x["host_ms"] for x in group],
        "start_skew_ms": (max(starts) - min(starts)) / 1e6,
        "end_skew_ms": (max(ends) - min(ends)) / 1e6,
        "dispatch_ms": dispatch.get("host_ms"),
        "slowest_rank": slowest["rank"],
        "slowest_ms": {k: slowest[k] for k in METRICS if k in slowest},
        "slowest_lanes": slowest.get("lanes"),
        "max_submit_ms": [x.get("max_submit_ms") for x in group],
        "num_alloc_retries_delta": [x["num_alloc_retries_delta"] for x in group],
        **{k: [x["memory_end"][k] for x in group] for k in PEAKS},
    }


def report(prefix, trace):
    groups = []
    for rank in range(4):
        data = read(f"{prefix}.rank{rank}.jsonl")
        if not data:
            raise ValueError("No completed prefill records")
        for seq, item in enumerate(data, 1):
            if item["rank"] != rank or item["seq"] != seq:
                raise ValueError("Out-of-order or missing sample")
            if rank == 0:
                groups.append([])
            if seq > len(groups):
                raise ValueError("Rank recorded extra samples")
            groups[seq - 1].append(item)
    by_round = {}
    for group in groups:
        x = group[0]
        if len(group) != 4 or any(
            v[k] != x[k] for v in group for k in ("round", "warm", "sizes", "widths", "mode")
        ):
            raise ValueError("Rank metadata differs")
        if not x["warm"]:
            by_round.setdefault(x["round"], []).append(group)
    if not by_round:
        raise ValueError("No formal prefills")
    windows = read(trace)
    if list(by_round) != list(range(1, len(windows) + 1)):
        raise ValueError("Round count differs from HTTP trace")
    rounds = []
    for number, win in enumerate(windows, 1):
        summary, events = win["summary"], win["events"]
        if not summary["complete"] or summary["round"] != number:
            raise ValueError("Incomplete or unordered HTTP round")
        calls = [e for e in events if e["phase"] == "prefill"]
        batch = by_round[number]
        sizes = [g[0]["sizes"] for g in batch]
        if (
            [e["sizes"] for e in calls] != sizes
            or len(calls) != summary["prefill_calls"]
            or sum(map(len, sizes)) != summary["arrivals"]
        ):
            raise ValueError("Prefills do not match HTTP trace")
        details = [summarize(g, d) for g, d in zip(batch, calls, strict=True)]
        ranks = [aggregate(list(rr)) for rr in zip(*batch, strict=True)]
        keys = ranks[0]["sum_ms"]
        rounds.append(
            {
                "round": number,
                "mode": batch[0][0]["mode"],
                "http": {
                    k: summary[k]
                    for k in (
                        "arrivals",
                        "prefill_calls",
                        "prefill_host_ms",
                        "decode_calls",
                        "decode_host_ms",
                        "full_refill_decodes",
                        "refill_decodes",
                    )
                    if k in summary
                },
                "rank_mean_sum_ms": {k: mean(r["sum_ms"][k] for r in ranks) for k in keys},
                "sum_slowest_ms": {
                    k: sum(x["slowest_ms"].get(k, 0) for x in details) for k in keys
                },
                "ranks": ranks,
                "prefills": details,
            }
        )
    return {"rounds": rounds}


if __name__ == "__main__":
    if sys.argv[1:2] == ["--report"]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--report", required=True)
        parser.add_argument("--trace", required=True)
        args = parser.parse_args()
        print(json.dumps(report(args.report, args.trace), allow_nan=False))
    else:
        from qwen_engine.startup import worker_cpus

        with worker_cpus():
            launch()

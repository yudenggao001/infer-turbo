"""Event-only S2 prefill probe for the .25/.26 TP4 serving path.

Run the usual server command with -m tests.rs34_probe in place of -m qwen_engine
and QWEN_RS34_OUT=/tmp/unique. Use python -m tests.rs34_probe --report /tmp/unique.
No torch imports are needed for the report. No prompt, output, slot or ID is logged.
"""

import json
import os
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import patch

SPANS = ((0, 6912), (6912, 6912), (13824, 6656))
TIMES = ("start", "forward", "rs", "head", "stage", "graph", "post", "end")


def lane_metrics(events, rs_start, rs_end, kinds):
    """Inputs are device milliseconds relative to the very same stream's start.

    The first attention in each lane has no incoming wait. Stages 1..126
    each have three ordered consumers. Two more waits belong to Last.finish.
    """
    lanes = [defaultdict(float) for _ in SPANS]
    cursor = iter(events)

    def next_time(label, lane):
        kind, i, timestamp = next(cursor)
        if (kind, i) != (label, lane):
            raise ValueError("Unexpected RS wave order")
        return timestamp

    prev = rs_start
    for i, out in enumerate(lanes):
        t = next_time("first", i)
        out["gdn_ms"] = t - prev
        prev = t
    gap = None
    key, previous = "gdn_ms", 2
    for j in range(378):
        stage, i = j // 3 + 1, j % 3
        before = next_time("take", i)
        if not j:
            gap = before - prev
        else:
            lanes[previous][key] += before - prev
        prev = next_time("ready", i)
        wait = prev - before
        lanes[i]["wait_ms"] += wait
        lanes[i]["max_wait_ms"] = max(lanes[i]["max_wait_ms"], wait)
        lanes[i]["wait_gt_100us"] += int(wait >= 0.1)
        key = "mlp_ms" if stage % 2 else kinds[stage // 2]
        previous = i
    tail = next_time("compact", -1)
    lanes[previous][key] += tail - prev
    tail_wait = 0
    for _ in range(2):
        before = next_time("take", 2)
        tail_wait += next_time("ready", 2) - before
    if next(cursor, None) is not None:
        raise ValueError("Unexpected RS tail")
    for (_, width), out in zip(SPANS, lanes, strict=True):
        out["rows"] = width
        out["main_ms"] = out["mlp_ms"] + out["gdn_ms"] + out["fia_ms"]
    return {
        "lanes": lanes,
        "take_count": 380,
        "gap_ms": gap,
        "compact_ms": rs_end - tail,
        "compact_wait_ms": tail_wait,
        "wait_ms": sum(x["wait_ms"] for x in lanes) + tail_wait,
        "main_ms": sum(x["main_ms"] for x in lanes) + rs_end - tail - tail_wait + gap,
    }


class Sample:
    """Reuse the large event pool. Only the two trailing events are per call."""

    def __init__(self, probe, seq):
        self.probe, self.seq = probe, seq
        self.detailed = probe.mode == "lanes" or (probe.mode == "mix" and (seq - 1) % 4 in (1, 2))
        self.edges = {}
        self.marks = []
        self.post = probe.event()
        self.end = probe.event()
        self.data = None
        self.path = False

    def mark(self, name):
        ev = self.post if name == "post" else self.end if name == "end" else self.probe.edges[name]
        now = monotonic_ns()
        ev.record(self.probe.stream)
        self.edges[name] = (now, ev)

    def lane(self, name, h=None):
        i = SPANS.index((h.batch.starts[0], h.batch.ids.size(1))) if h is not None else -1
        ev = self.probe.pool[len(self.marks)]
        ev.record(self.probe.stream)
        self.marks.append((name, i, ev))

    def resolve(self):
        t0 = monotonic_ns()
        if not self.path or tuple(self.edges) != TIMES:
            raise ValueError("Missing S2 RS plan, compact tail or prime graph")
        host, start = self.edges["start"]
        stamps = {"start": 0}
        for key in TIMES[1:-1]:
            stamps[key] = start.elapsed_time(self.edges[key][1])
        fields = {
            "rank": self.probe.rank,
            "seq": self.seq,
            "formal": self.seq - self.probe.warm,
            "mode": "lanes" if self.detailed else "coarse",
            "start_ns": host,
            "host_ms": (self.edges["end"][0] - host) / 1e6,
            "host_rs_submit_ms": (self.edges["head"][0] - self.edges["rs"][0]) / 1e6,
            "host_graph_submit_ms": (self.edges["post"][0] - self.edges["graph"][0]) / 1e6,
            "host_post_ms": (self.edges["end"][0] - self.edges["post"][0]) / 1e6,
            "setup_ms": stamps["forward"],
            "embed_ms": stamps["rs"] - stamps["forward"],
            "rs_ms": stamps["head"] - stamps["rs"],
            "head_ms": stamps["stage"] - stamps["head"],
            "stage_ms": stamps["graph"] - stamps["stage"],
            "graph_ms": stamps["post"] - stamps["graph"],
            "through_graph_ms": stamps["post"],
        }
        if self.detailed:
            marks = ((name, i, start.elapsed_time(ev)) for name, i, ev in self.marks)
            fields.update(lane_metrics(marks, stamps["rs"], stamps["head"], self.probe.kinds))
        fields["resolve_ms"] = (monotonic_ns() - t0) / 1e6
        self.data = fields

    def finish(self):
        if self.data is None:
            self.resolve()
        post = self.post.elapsed_time(self.end)
        self.data.update(post_ms=post, device_ms=self.data["through_graph_ms"] + post)
        self.probe.output.write(json.dumps(self.data, separators=(",", ":")) + "\n")
        self.probe.output.flush()


class Probe:
    def __init__(self, model, output, npu, mode, warm, count):
        if mode not in ("coarse", "lanes", "mix") or warm < 0 or count < 1:
            raise ValueError("Invalid QWEN_RS34_MODE, WARM or REQUESTS")
        self.rank, self.output = model.rank, output
        self.mode, self.warm, self.limit = mode, warm, warm + count
        self.kinds = [
            "fia_ms" if kind == "full_attention" else "gdn_ms" for kind in model.cfg.layer_types
        ]
        self.stream = npu.current_stream()
        self.event = lambda: npu.Event(enable_timing=True)
        self.edges = {name: self.event() for name in TIMES[:-2]}
        self.pool = [] if mode == "coarse" else [self.event() for _ in range(764)]
        self.current = None
        self.pending = []
        self.seq = 0

    def install(self, stack, runner, rs_prefill, rs_last):
        m = runner.model
        prime = m.graphs["prime", 1, 20480]
        if not (
            m.tp == 4
            and m.rs_plan is not None
            and m.rs_prefill == "1"
            and m.rs_last
            and m.rs_parallel
            and m.rs_order == "wave"
            and m.rs_slice == 6912
            and len(self.kinds) == 64
            and self.kinds[0] == "gdn_ms"
            and self.kinds[-1] == "fia_ms"
        ):
            raise ValueError("Probe requires the 20480 TP4 S2 wave + RS_LAST + prime path")

        def replace(obj, attr, fn):
            stack.enter_context(patch.object(obj, attr, fn))

        original_prefill, original_decode = runner.prefill, runner.decode
        original_forward, original_rs = m.forward, rs_prefill.forward
        prime_replay, replay = prime.replay, prime.graph.replay

        def prefill(rows, ids, starts, next_ids=None, *, lengths=None):
            if self.seq >= self.limit:
                return original_prefill(rows, ids, starts, next_ids, lengths=lengths)
            if not m.rs_plan.matches(m, ids, rows, starts, next_ids, lengths):
                raise ValueError("RS34 rejects non-singleton or partial prefills")
            # Consecutive prefills can precede the first decode. The previous
            # token.tolist() already completed its prime graph. Do not touch
            # the trailing event until decode has consumed the pending packet.
            if self.pending and self.pending[-1].data is None:
                self.pending[-1].resolve()
            self.seq += 1
            sample = self.current = Sample(self, self.seq)
            try:
                sample.mark("start")
                out = original_prefill(rows, ids, starts, next_ids, lengths=lengths)
                sample.mark("end")
                self.pending.append(sample)
                return out
            finally:
                self.current = None

        def decode(*args, **kwargs):
            out = original_decode(*args, **kwargs)
            # Target verification has transferred the result to the host on
            # this rank. Read only events that precede that existing fence.
            if self.pending:
                for sample in self.pending:
                    sample.finish()
                self.pending.clear()
            return out

        def forward(batch):
            sample = self.current
            if sample is None:
                return original_forward(batch)
            sample.mark("forward")
            sample.path = getattr(
                batch, "rs_segments", None
            ) is m.rs_plan.template.rs_segments and getattr(batch, "rs_last", None) == (128, 4096)
            out = original_forward(batch)
            sample.mark("head")
            return out

        def rs(*args, **kwargs):
            if self.current is not None:
                self.current.mark("rs")
            return original_rs(*args, **kwargs)

        def stage(*args, **kwargs):
            if self.current is not None:
                self.current.mark("stage")
            return prime_replay(*args, **kwargs)

        def graph():
            if self.current is not None:
                self.current.mark("graph")
            result = replay()
            if self.current is not None:
                self.current.mark("post")
            return result

        replace(runner, "prefill", prefill)
        replace(runner, "decode", decode)
        replace(m, "forward", forward)
        replace(rs_prefill, "forward", rs)
        replace(prime, "replay", stage)
        replace(prime, "graph", SimpleNamespace(replay=graph))
        if self.mode == "coarse":
            return

        half = rs_prefill._Half
        submit, take, finish = half.submit, half.take, rs_last.Last.finish

        def submit_mark(h, *args):
            if h.pending is None and self.current is not None and self.current.detailed:
                self.current.lane("first", h)
            return submit(h, *args)

        def take_mark(h):
            sample = self.current
            if sample is None or not sample.detailed:
                return take(h)
            sample.lane("take", h)
            result = take(h)
            sample.lane("ready", h)
            return result

        def finish_mark(obj, *args):
            if self.current is not None and self.current.detailed:
                self.current.lane("compact")
            return finish(obj, *args)

        replace(half, "submit", submit_mark)
        replace(half, "take", take_mark)
        replace(rs_last.Last, "finish", finish_mark)


def launch():
    import torch

    from qwen_engine import cli, rs_last, rs_prefill, server

    prefix = os.environ["QWEN_RS34_OUT"]
    mode = os.getenv("QWEN_RS34_MODE", "lanes")
    warm = int(os.getenv("QWEN_RS34_WARM", "4"))
    count = int(os.getenv("QWEN_RS34_REQUESTS", "16"))
    serve = server.serve

    def observed(runner, tokenizer, args):
        m = runner.model
        with ExitStack() as stack:
            path = Path(f"{prefix}.rank{m.rank}.jsonl")
            output = stack.enter_context(path.open("x", encoding="utf-8"))
            probe = Probe(m, output, torch.npu, mode, warm, count)
            probe.install(stack, runner, rs_prefill, rs_last)
            return serve(runner, tokenizer, args)

    with patch.object(server, "serve", observed):
        cli.main()


def report(prefix):
    by_seq = defaultdict(list)
    for rank in range(4):
        path = Path(f"{prefix}.rank{rank}.jsonl")
        with path.open(encoding="utf-8") as file:
            for seq, line in enumerate(file, 1):
                item = json.loads(line)
                if item["seq"] != seq or item["rank"] != rank:
                    raise ValueError("Missing or duplicated sample")
                by_seq[seq].append(item)
    if not by_seq:
        raise ValueError("No completed prefills")
    print(
        "formal mode  device_ms[r0..3] host_ms rs_ms main_ms wait_ms lanes_main lanes_wait"
        " compact_ms head_ms stage_ms graph_ms post_ms start_skew_ms resolve_ms"
    )
    for group in by_seq.values():
        if len(group) != 4 or len({(x["formal"], x["mode"]) for x in group}) != 1:
            raise ValueError("Unaligned rank samples")

        def avg(key, group=group):
            return f"{mean(item[key] for item in group):.2f}" if key in group[0] else "-"

        def lanes(key, group=group):
            if "lanes" not in group[0]:
                return "-"
            return "/".join(f"{mean(x['lanes'][i][key] for x in group):.2f}" for i in range(3))

        starts = [x["start_ns"] for x in group]
        print(
            group[0]["formal"],
            group[0]["mode"],
            "/".join(f"{x['device_ms']:.1f}" for x in group),
            avg("host_ms"),
            avg("rs_ms"),
            avg("main_ms"),
            avg("wait_ms"),
            lanes("main_ms"),
            lanes("wait_ms"),
            avg("compact_ms"),
            avg("head_ms"),
            avg("stage_ms"),
            avg("graph_ms"),
            avg("post_ms"),
            f"{(max(starts) - min(starts)) / 1e6:.2f}",
            avg("resolve_ms"),
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--report"]:
        report(sys.argv[2])
    else:
        launch()

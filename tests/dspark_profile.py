"""Synchronized replay with rank-zero event attribution. No HTTP performance claims."""

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine import cli
from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.scheduler import Dispatch
from tests.stream_profile import continuous


class Events:
    def __init__(self):
        self.records = defaultdict(list)
        self.hist = Counter()
        self.width = Counter()
        self.phase = "warm"

    def wrap(self, obj, name, key):
        fn = getattr(obj, name)

        def timed(*a, **kw):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            val = fn(*a, **kw)
            end.record()
            self.records[self.phase + "_" + key].append((start, end))
            return val

        setattr(obj, name, timed)

    def hooks(self, r):
        m = r.model
        for name in ["prefill", "decode"]:

            def instrument(fn, phase):
                def run(*a, **kw):
                    self.phase = phase
                    out = fn(*a, **kw)
                    if phase == "decode":
                        self.hist.update(map(len, out))
                        self.width[r.last_width] += 1
                    return out

                return run

            setattr(r, name, instrument(getattr(r, name), name))
        for key, g in m.graphs.items():
            if key[0] in ["target", "short", "draft", "refresh"]:
                self.wrap(g, "replay", key[0])
        if getattr(m, "dspark", None):
            self.wrap(m.dspark, "propose", "dspark")
            self.wrap(m.dspark, "write_context", "write_context")
            for graph in m.dspark.graphs.values():
                self.wrap(graph, "run", "proposal_graph")

    def report(self):
        data = {}
        for name, records in self.records.items():
            vals = [a.elapsed_time(b) for a, b in records]
            data[name] = {
                "calls": len(vals),
                "total_ms": sum(vals),
                "mean_ms": sum(vals) / len(vals),
            }
        return {
            "events": data,
            "returned_tokens_histogram": dict(self.hist),
            "widths": dict(self.width),
        }


def main():
    import torch_npu  # noqa: F401

    case, output, inputs = sys.argv[1:4]
    del sys.argv[1:4]
    a = cli.arguments()
    cli.configure_collectives(a)
    dev = "npu:" + os.environ["LOCAL_RANK"]
    torch.npu.set_device(dev)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        with torch.inference_mode():
            kw = {"dspark": a.dspark} if getattr(a, "dspark", None) else {}
            m = cli.Model(
                a.model,
                device=dev,
                slots=a.slots,
                max_length=a.max_length,
                kv_tokens=a.kv_tokens,
                draft=a.mtp,
                dtype=torch.bfloat16,
                ssm_dtype=torch.bfloat16,
                gdn_backend="infer_ops",
                **kw,
            )
            r = cli.Runner(m)
            capture(m, a.graph_batches)
            d = Dispatch(r)
            if m.rank:
                return d.follow()
            try:
                digest, rows = read_inputs(Path(inputs), case)
                n = CASES[case].concurrency
                if case == "S1":
                    rows = rows[:8]
                continuous(r, [dict(x, max_tokens=16) for x in rows[:n]], a.chunk, n)
                ev = Events()
                ev.hooks(r)
                stats = continuous(r, rows, a.chunk, n)
                torch.npu.synchronize()
                result = dict(
                    case=case,
                    input_sha256=digest,
                    requests=len(rows),
                    concurrency=n,
                    **stats,
                    **ev.report(),
                )
                with Path(output).open("x") as f:
                    json.dump(result, f, indent=2)
                print("OK", case, stats["prefill"], ev.width, flush=True)
            finally:
                d.stop()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Offline DSpark lead audit. No request text or token IDs are persisted."""

import json
import os
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_engine import cli
from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.scheduler import Dispatch
from tests.stream_profile import continuous


class LeadAudit:
    """Separate history replacements from neural misses before pending is overwritten."""

    def __init__(self, runner):
        self.vocab = set(runner.model.dspark.ids.tolist())
        self.counts = Counter()
        self.sources = []
        self.runner = runner
        self.decode = runner.decode
        runner.decode = self.run
        if runner.model.expand:
            self.extend = runner._extend
            runner._extend = self.stage

    def stage(self, rows, width):
        self.extend(rows, width)
        self.sources = [bool(self.runner.lookup.leads[r]) for r in rows]

    def run(self, rows, **kwargs):
        self.sources = [True] * len(rows)
        if not self.runner.model.expand and self.runner.lookup:
            self.sources = [bool(self.runner.lookup.leads[r]) for r in rows]
        out = self.decode(rows, **kwargs)
        self.counts["calls"] += 1
        for neural, packet in zip(self.sources, out, strict=True):
            source = "neural" if neural else "history"
            self.counts[source + "_rows"] += 1
            if len(packet) == 1:
                self.counts[source + "_miss"] += 1
                if neural and packet[0] not in self.vocab:
                    self.counts["outside_vocabulary"] += 1
        return out


def main():
    import torch_npu  # noqa: F401

    case, output, inputs, scales = sys.argv[1:5]
    del sys.argv[1:5]
    a = cli.arguments()
    cli.configure_collectives(a)
    dev = "npu:" + os.environ["LOCAL_RANK"]
    torch.npu.set_device(dev)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        with torch.inference_mode():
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
                dspark=a.dspark,
            )
            capture(m, a.graph_batches)
            weight = m.dspark.w2
            base = weight.clone()
            for factor in map(float, scales.split(",")):
                # Preserve the graph's original storage and leave the target untouched.
                weight.copy_(base * factor)
                torch.npu.synchronize()
                r = cli.Runner(m)
                d = Dispatch(r)
                if m.rank:
                    d.follow()
                    continue
                try:
                    digest, rows = read_inputs(Path(inputs), case)
                    n = CASES[case].concurrency
                    continuous(r, [dict(x, max_tokens=16) for x in rows[:n]], a.chunk, n)
                    audit = LeadAudit(r)
                    stats = continuous(r, rows, a.chunk, n)
                    torch.npu.synchronize()
                    result = dict(
                        case=case,
                        input_sha256=digest,
                        requests=len(rows),
                        concurrency=n,
                        factor=factor,
                        counts=dict(audit.counts),
                        **stats,
                    )
                    with Path(output + f".{factor}.json").open("x") as f:
                        json.dump(result, f, indent=2)
                    print("OK", case, factor, audit.counts, flush=True)
                finally:
                    d.stop()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

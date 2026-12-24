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


class RouteAudit:
    """Track actual rollouts separately from the slots that eventually consume them."""

    def __init__(self, runner):
        self.runner = runner
        self.counts = Counter()
        self.pending = {}
        self.credit = {}
        self.prefill, runner.prefill = runner.prefill, self.prime
        self.decode, runner.decode = runner.decode, self.run
        runner.record_emission = self.emit
        spark = runner.model.dspark
        self.lead = spark.lead
        self.propose, spark.propose = spark.propose, self.parallel
        if runner.model.expand:
            self.extend, runner._extend = runner._extend, self.stage

    def parallel(self, *args, **kwargs):
        self.route = "fixed" if self.lead else "dspark"
        return self.propose(*args, **kwargs)

    def record(self, rows, phase):
        self.counts[phase + "_" + self.route] += 1
        for row in rows:
            self.pending[row] = self.route

    def prime(self, rows, *args, **kwargs):
        self.route = "mtp"
        out = self.prefill(rows, *args, **kwargs)
        if out is not None:
            self.record(rows, "prefill")
        return out

    def snapshot(self, rows):
        lookup = self.runner.lookup
        if lookup is None:
            self.leads = [self.runner.proposal_steps] * len(rows)
            self.lengths = self.leads
        else:
            self.leads = [lookup.leads[r] for r in rows]
            self.lengths = [lookup.lengths[r] for r in rows]

    def stage(self, rows, width):
        self.extend(rows, width)
        self.snapshot(rows)

    def run(self, rows, **kwargs):
        self.route = "mtp"
        if not self.runner.model.expand:
            self.snapshot(rows)
        out = self.decode(rows, **kwargs)
        if self.runner.last_skipped:
            self.route = "history"
        self.counts["calls"] += 1
        for row, packet, lead, length in zip(rows, out, self.leads, self.lengths, strict=True):
            source = self.pending[row] if lead else "history"
            self.counts[source + "_rows"] += 1
            self.counts[source + "_miss"] += int(len(packet) == 1)
            # 'fixed' is one combined rollout, but positions are credited to
            # the proposer that supplied them. Never count padding or correction.
            parts = self.split(source, lead, length)
            for name, n in parts:
                self.counts[name + "_proposed"] += n
            accepted = len(packet) - 1
            assert 0 <= accepted <= length
            self.credit[row] = self.split(source, lead, accepted)
            for name, n in self.credit[row]:
                self.counts[name + "_verified"] += n
        self.record(rows, "decode")
        return out

    def split(self, source, lead, n):
        prefix = min(n, lead)
        if source == "fixed":
            first = min(prefix, self.lead)
            return [("mtp", first), ("dspark", prefix - first), ("history", n - prefix)]
        return [(source, prefix), ("history", n - prefix)]

    def emit(self, row, emitted):
        for name, n in self.credit.pop(row):
            used = min(n, emitted)
            self.counts[name + "_emitted"] += used
            emitted -= used
        assert 0 <= emitted <= 1
        self.counts["corrections"] += emitted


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
                    audit = RouteAudit(r) if os.getenv("AUDIT_ROUTES") == "1" else LeadAudit(r)
                    stats = continuous(r, rows, a.chunk, n)
                    if isinstance(audit, RouteAudit):
                        c = audit.counts
                        assert not audit.credit
                        assert (
                            sum(c[k + "_emitted"] for k in ("dspark", "mtp", "history"))
                            + (c["corrections"] + len(rows))
                            == stats["outputs"]["all"]["emitted"]
                        )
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

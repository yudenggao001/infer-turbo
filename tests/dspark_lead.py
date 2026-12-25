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
        if getattr(spark, "compact", False):
            self.write_context, spark.write_context = spark.write_context, self.context
        if runner.model.expand:
            self.extend, runner._extend = runner._extend, self.stage

    def parallel(self, *args, **kwargs):
        self.route = "fixed" if self.lead else "dspark"
        return self.propose(*args, **kwargs)

    def context(self, states, batch):
        packed = getattr(batch, "ds_context", None)
        if batch.prefill and isinstance(packed, tuple):
            spans, rows = packed
            assert len(rows) == sum(j - i for i, j in spans)
            self.counts["compact_dispatches"] += 1
            self.counts["compact_target_rows"] += batch.ids.numel()
            self.counts["compact_context_rows"] += len(rows)
        return self.write_context(states, batch)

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


def prefill_trials(scales, model, case):
    """Use the same weights and decode graphs across scheduling probes."""
    if scales == "streams":
        if case != "S4" or not model.rs_parallel or model.rs_unplanned_period != 4:
            raise ValueError("Expected unplanned S4 with parallel RS")
        for name, parallel, interval, order in (
            ("control", False, 0, "stagger"),
            ("dual", True, 4, "stagger"),
            ("wave", True, 4, "wave"),
            ("tight", True, 2, "stagger"),
            ("single", False, 4, "stagger"),
            ("long", True, 8, "stagger"),
            ("repeat", False, 0, "stagger"),
        ):
            model.rs_parallel, model.rs_unplanned_period, model.rs_order = parallel, interval, order
            yield (
                name,
                1.0,
                {
                    "QWEN_RS_PARALLEL": str(int(parallel)),
                    "QWEN_RS_UNPLANNED_PERIOD": str(interval),
                    "QWEN_RS_ORDER": order,
                },
            )
        return
    if scales == "align":
        if case != "S4" or not model.rs_three_min or model.rs_boundary != 128:
            raise ValueError("Expected three-way packed RS")
        for i, tolerance in enumerate((128, 256, 512, 768, 1024, 1536, 2048, 128)):
            model.rs_boundary = tolerance
            name = "control" if i == 0 else "repeat" if i == 7 else f"snap{tolerance}"
            yield name, 1.0, {"QWEN_RS_BOUNDARY": str(tolerance)}
        return
    if scales == "fence":
        if case != "S2" or not model.rs_plan or model.rs_order != "wave":
            raise ValueError("Expected planned wave prefill on S2")
        for name, interval, compact, minimum in (
            ("control", 4, False, 12),
            ("tight", 2, True, 12),
            ("relax", 8, True, 12),
            ("tail", 8, True, 8),
            ("copy", 2, True, 8),
            ("repeat", 4, False, 12),
        ):
            model.rs_period = interval
            model.dspark.compact = compact
            model.row_lookup = model.direct = minimum
            yield (
                name,
                1.0,
                {
                    "QWEN_RS_PERIOD": str(interval),
                    "QWEN_DSPARK_COMPACT": str(int(compact)),
                    "QWEN_LOOKUP_DIRECT": str(minimum),
                    "QWEN_LOOKUP_ROW": str(minimum),
                },
            )
        return
    if scales in ("budget", "overlap"):
        if case != "S4" or not model.dspark.compact or model.rs_order != "stagger":
            raise ValueError("Expected S4 compact with stagger")
        for name, size in (
            ("control", 20480),
            ("small", 18432),
            ("near", 19968),
            ("medium", 21504),
            ("large", 22528),
            ("full", 24576),
            ("wide", 26624),
            ("max", 28672),
            ("repeat", 20480),
        ):
            yield name, 1.0, {"--chunk": str(size)}
        return
    if scales == "long":
        if case != "S2" or not model.dspark.compact or not model.rs_plan:
            raise ValueError("Expected compact S2 with a reusable prefill plan")
        for name, order, period, minimum, percent, route in (
            ("control", "wave", 4, 12, 50, 7),
            ("stagger", "stagger", 0, 12, 50, 7),
            ("early", "wave", 4, 8, 50, 7),
            ("copy", "wave", 4, 10, 50, 7),
            ("wide", "wave", 4, 10, 25, 7),
            ("hard", "wave", 4, 10, 50, -2),
            ("repeat", "wave", 4, 12, 50, 7),
        ):
            model.rs_order, model.rs_period = order, period
            model.row_lookup = model.direct = minimum
            model.expand_percent, model.spark_route = percent, route
            yield (
                name,
                1.0,
                {
                    "QWEN_RS_ORDER": order,
                    "QWEN_RS_PERIOD": str(period),
                    "QWEN_LOOKUP_DIRECT": str(minimum),
                    "QWEN_LOOKUP_ROW": str(minimum),
                    "QWEN_LOOKUP_EXPAND_PERCENT": str(percent),
                    "QWEN_DSPARK_ROUTE": str(route),
                },
            )
        return
    if scales == "copy":
        if case != "S4" or model.draft != 15 or not model.expand or model.proposal_steps != 7:
            raise ValueError("Row-history comparison needs two S4 verification widths")
        for name, matched, percent, direct in (
            ("copy8", 8, 50, 8),
            ("copy12", 12, 50, 12),
            ("narrow", 8, 100, 8),
            ("wide", 8, 25, 8),
            ("copy16", 16, 50, 16),
            ("repeat", 8, 50, 8),
        ):
            model.row_lookup, model.expand_percent, model.direct = matched, percent, direct
            yield (
                name,
                1.0,
                {
                    "QWEN_LOOKUP_ROW": str(matched),
                    "QWEN_LOOKUP_EXPAND_PERCENT": str(percent),
                    "QWEN_LOOKUP_DIRECT": str(direct),
                },
            )
        return
    if scales == "ops":
        if case != "S4" or model.rs_mlp is None or model.rs_order != "stagger":
            raise ValueError("Expected S4 compact with stagger and RS_MLP")
        fused = model.rs_mlp
        for name, fusion, minimum, threshold, refill in (
            ("control", 1, 12288, 6, 6),
            ("normal", 0, 12288, 6, 6),
            ("small", 1, 10240, 6, 6),
            ("large", 1, 16384, 6, 6),
            ("late", 1, 12288, 7, 6),
            ("wait", 1, 12288, 6, 10),
            ("quick", 1, 12288, 6, 2),
            ("repeat", 1, 12288, 6, 6),
        ):
            model.rs_mlp = fused if fusion else None
            model.rs_three_min, model.spark_route = minimum, threshold
            os.environ["QWEN_REFILL_FULL_ROUNDS"] = str(refill)
            yield (
                name,
                1.0,
                {
                    "QWEN_RS_MLP": str(fusion),
                    "QWEN_RS_THREE_MIN": str(minimum),
                    "QWEN_DSPARK_ROUTE": str(threshold),
                    "QWEN_REFILL_FULL_ROUNDS": str(refill),
                },
            )
        return
    if scales == "history":
        if case != "S5" or not model.mid_min or not model.dspark.compact:
            raise ValueError("History diagnostics require the compact S5 profile")
        for name, minimum, after, direct, route in (
            ("control", 4, 1, 10, 8),
            ("mid6", 6, 1, 10, 8),
            ("mid8", 8, 1, 10, 8),
            ("after3", 4, 3, 10, 8),
            ("direct8", 6, 1, 8, 8),
            ("hard", 6, 1, 10, -1),
            ("repeat", 4, 1, 10, 8),
        ):
            model.mid_min, model.mid_after, model.direct, model.spark_route = (
                minimum,
                after,
                direct,
                route,
            )
            yield (
                name,
                1.0,
                {
                    "QWEN_LOOKUP_MID": str(minimum),
                    "QWEN_LOOKUP_MID_AFTER": str(after),
                    "QWEN_LOOKUP_DIRECT": str(direct),
                    "QWEN_DSPARK_ROUTE": str(route),
                },
            )
        return
    if scales != "packed":
        for value in map(float, scales.split(",")):
            yield str(value), value, {}
        return
    if case != "S4" or not model.dspark.compact or model.rs_parallel:
        raise ValueError("Packed diagnostics require the single-group compact S4 profile")
    for name, period, order, minimum, route in (
        ("control", 0, "wave", 12288, 6),
        ("pace4", 4, "wave", 12288, 6),
        ("pace8", 8, "wave", 12288, 6),
        ("small", 4, "wave", 10240, 6),
        ("stagger", 0, "stagger", 12288, 6),
        ("route7", 4, "wave", 12288, 7),
        ("repeat", 0, "wave", 12288, 6),
    ):
        model.rs_packed_period = period
        model.rs_order = order
        model.rs_three_min = minimum
        model.spark_route = route
        yield (
            name,
            1.0,
            {
                "QWEN_RS_PACKED_PERIOD": str(period),
                "QWEN_RS_ORDER": order,
                "QWEN_RS_THREE_MIN": str(minimum),
                "QWEN_DSPARK_ROUTE": str(route),
            },
        )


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
            for label, factor, settings in prefill_trials(scales, m, case):
                # Preserve the graph's original storage and leave the target untouched.
                weight.copy_(base * factor)
                torch.npu.synchronize()
                if scales == "streams":
                    # HCCL allocates its second group's buffer at the first
                    # gather. Do not hold slabs left by a different topology.
                    torch.npu.empty_cache()
                r = cli.Runner(m)
                d = Dispatch(r)
                if m.rank:
                    d.follow()
                    continue
                try:
                    digest, rows = read_inputs(Path(inputs), case)
                    n = CASES[case].concurrency
                    chunk = int(settings.get("--chunk", a.chunk))
                    continuous(r, [dict(x, max_tokens=16) for x in rows[:n]], chunk, n)
                    audit = RouteAudit(r) if os.getenv("AUDIT_ROUTES") == "1" else LeadAudit(r)
                    if settings:
                        torch.npu.reset_peak_memory_stats()
                        before = torch.npu.memory_stats().get("num_alloc_retries")
                    stats = continuous(r, rows, chunk, n)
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
                    if settings:
                        result["settings"] = settings
                        memory = torch.npu.memory_stats()
                        after = memory.get("num_alloc_retries")
                        result["rank0"] = {
                            "allocated_peak": memory.get("allocated_bytes.all.peak"),
                            "reserved_peak": memory.get("reserved_bytes.all.peak"),
                            "retries": None if after is None or before is None else after - before,
                        }
                        print(
                            "PROBE",
                            label,
                            stats["prefill"]["ms"],
                            stats["synchronized_wall_ms"],
                            flush=True,
                        )
                    with Path(output + f".{label}.json").open("x") as f:
                        json.dump(result, f, indent=2)
                    print("OK", case, factor, audit.counts, flush=True)
                finally:
                    if isinstance(getattr(m.dspark.propose, "__self__", None), RouteAudit):
                        owner = m.dspark.propose.__self__
                        m.dspark.propose = owner.propose
                        if hasattr(owner, "write_context"):
                            m.dspark.write_context = owner.write_context
                    d.stop()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

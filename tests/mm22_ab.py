"""Compare two independently captured TP4 S2/S5 runs. Never write prompts or generated IDs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from tests.rollout_ab import observed


def encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(encoded(data)).hexdigest()


def tensor_bytes(value):
    # Hash the original storage words, including BF16 negative zero.
    return value.contiguous().cpu().view(torch.uint8).numpy().tobytes()


class AuditRunner(Runner):
    def __init__(self, model):
        super().__init__(model)
        self.hidden = hashlib.sha256()
        self.trace = hashlib.sha256()
        self.packets = self.positions_checked = self.small_packets = 0

    def decode(self, rows, *, width=None):
        output = super().decode(rows, width=width)
        graph = self.model.graphs["target", len(rows), self.last_width]
        h, _ = graph.result
        if graph.verification is None or h.dtype != torch.bfloat16:
            raise RuntimeError("Expected chained target verification and BF16 hidden states")
        self.hidden.update(encoded(list(h.shape)))
        self.hidden.update(tensor_bytes(h))
        # The verification packet contains the proposed IDs and full target top-1.
        self.trace.update(tensor_bytes(graph.verification))
        self.trace.update(
            encoded(
                [
                    list(rows),
                    self.last_width,
                    self.last_skipped,
                    output,
                    [self.counts[i] for i in rows],
                    [self.positions[i] for i in rows],
                ]
            )
        )
        self.packets += 1
        self.positions_checked += len(rows) * self.last_width
        self.small_packets += int(len(rows) * self.last_width <= 32)
        return output

    def finish(self):
        data = self.hidden.digest() + self.trace.digest()
        local = torch.tensor(list(data), device=self.model.device, dtype=torch.int32)
        gathered = local.new_empty(len(data) * self.model.tp)
        dist.all_gather_into_tensor(gathered, local)
        ranks = gathered.view(self.model.tp, -1).cpu().tolist()
        return {
            "packets": self.packets,
            "small_packets": self.small_packets,
            "positions": self.positions_checked,
            "target_hidden_bf16": [bytes(row[:32]).hex() for row in ranks],
            "verification_and_acceptance": [bytes(row[32:]).hex() for row in ranks],
        }


def capture_checked(model, slots):
    sizes = list(range(1, slots + 1))
    op = getattr(model, "mm22", None)
    if op is None:
        capture(model, sizes)
        return []
    seen = set()
    middle = set()
    kernel = op.kernel

    def check(x, w, scale, step, mode):
        record = (x.size(0), scale.numel(), x.size(1))
        seen.add(record)
        graph = model.layout.capture
        if graph is not None:
            if graph.b.prefill or not graph.inputs.target:
                raise RuntimeError("MM22 entered a prefill or draft graph")
            if graph.b.ids.size(1) == 16:
                middle.add(record)
        return kernel(x, w, scale, step, mode)

    op.kernel = check
    try:
        capture(model, sizes)
    finally:
        op.kernel = kernel
    expected = {
        (m, n, k)
        for m in (8, 32)
        for n, k in ((5120, 4352), (4096, 5120), (3584, 5120), (5120, 1536))
    }
    if not expected.issubset(seen) or any(m > 32 for m, _, _ in seen):
        raise RuntimeError("Incomplete MM22 coverage during graph capture")
    if model.mid_min:
        # B2 x W8 and B1 x W16 both have 16 rows. Check the actual graph width.
        expected_mid = {
            (16 * batch, n, k)
            for batch in sizes
            if 16 in model.decode_widths(batch) and 16 * batch <= 32
            for _, n, k in expected
        }
        if not expected_mid or middle != expected_mid:
            raise RuntimeError("Missing or unexpected MM22 middle-width capture")
    return sorted(seen)


def execute(runner, rows, n, chunk, repeat):
    """Workers receive the same commands; ordinary Runner is used for timing."""
    dispatch = Dispatch(runner)
    dist.barrier()
    result = []
    if runner.model.rank:
        dispatch.follow()
    else:
        try:
            for _ in range(repeat):
                output, stats = observed(runner, rows, chunk, n)
                result.append((digest(output), stats))
        finally:
            dispatch.stop()
    torch.npu.synchronize()
    dist.barrier()
    return result


def summarize(stats):
    wall = stats["synchronized_wall_ms"]
    batches = stats["decode_by_batch"].values()
    out = stats["outputs"]["all"]
    return {
        "total_ms": wall,
        "prefill_ms": stats["prefill"]["ms"],
        "decode_ms": sum(v["ms"] for v in batches),
        "decodes": int(sum(v["calls"] for v in batches)),
        "output_tokens": out["emitted"],
        "output_tok_s": out["emitted"] * 1000 / wall,
        "mean_ttft_ms": out["ttft_ms"],
        "mean_tpot_ms": out["tpot_ms"],
    }


def compatible(control, config, audit):
    if control.get("mode") != "0" or control.get("config") != config:
        raise ValueError("Wrong reference or differing workload, layout or QWEN flags")
    mismatches = [k for k, v in audit.items() if control["audit"].get(k) != v]
    if mismatches:
        raise ValueError(f"Different audit fields: {mismatches}")


def summarize_pair(base, current):
    return {
        "throughput_ratio": current["output_tok_s"] / base["output_tok_s"],
        "decode_saved_ms": base["decode_ms"] - current["decode_ms"],
        "total_saved_ms": base["total_ms"] - current["total_ms"],
    }


def publish(args, report):
    if args.record:
        with args.record.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2)
    else:
        ref = json.loads(args.compare.read_text(encoding="utf8"))
        compatible(ref, report["config"], report["audit"])
        report["delta"] = summarize_pair(ref["median"], report["median"])
    print(json.dumps(report, sort_keys=True), flush=True)


@torch.inference_mode()
def run(args, device):
    data_sha, rows = read_inputs(args.inputs, args.case)
    n = CASES[args.case].concurrency
    if args.limit:
        if not n <= args.limit <= len(rows):
            raise ValueError("Supply one or more complete waves up to the frozen case size")
        rows = rows[: args.limit]
    slots = max(2, n)
    kv = 147456 if args.case == "S2" else 98304
    model = Model(
        args.model,
        device=device,
        slots=slots,
        max_length=75808,
        kv_tokens=kv,
        draft=31,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if not (
        model.mtp_steps == 7
        and model.expand
        and model.direct
        and model.fia_rows == 20
        and os.getenv("QWEN_GRAPH_CHAIN") == "1"
    ):
        raise ValueError("Use the .21 S2/S5 MTP7 profile with chained target graphs")
    config = {
        "case": args.case,
        "data_sha256": data_sha,
        "requests": len(rows),
        "chunk": 20480,
        "kv_tokens": kv,
        "concurrency": n,
        "slots": slots,
        "qwen_flags_sha256": digest(
            {k: v for k, v in os.environ.items() if k.startswith("QWEN_") and k != "QWEN_MM22"}
        ),
    }
    captured = capture_checked(model, slots)
    # Run the complete selected stream once with hidden/packet auditing before
    # timing it on a fresh Runner with no per-packet hashing or extra host copies.
    checker = AuditRunner(model)
    audited = execute(checker, rows, n, 20480, 1)
    audit = checker.finish()
    if not audit["small_packets"]:
        raise ValueError("No eligible verification packets")
    if not model.rank:
        audit["output_ids_sha256"] = audited[0][0]
    # Synchronize rank-zero validation failures so no peer starts another
    # dispatch loop after the reference comparison has already failed.
    error = None
    if not model.rank and args.compare:
        try:
            compatible(json.loads(args.compare.read_text(encoding="utf8")), config, audit)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            error = exc
    status = torch.tensor([int(error is not None)], device=device, dtype=torch.int32)
    dist.broadcast(status, 0)
    if status.item():
        raise RuntimeError("MM22 A/B correspondence failed before timing") from error
    timed = execute(Runner(model), rows, n, 20480, args.repeat)
    if not model.rank:
        if any(d != audit["output_ids_sha256"] for d, _ in timed):
            raise RuntimeError("Timed output changed after the audited pass")
        samples = [summarize(stats) for _, stats in timed]
        med = {k: median(sample[k] for sample in samples) for k in samples[0]}
        publish(
            args,
            {
                "mode": os.getenv("QWEN_MM22", "0"),
                "config": config,
                "captured_mnk": captured,
                "audit": audit,
                "samples": samples,
                "median": med,
            },
        )


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--case", choices=("S2", "S5"), required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--repeat", type=int, default=1)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", type=Path)
    group.add_argument("--compare", type=Path)
    args = p.parse_args(argv)
    if not 1 <= args.repeat <= 8:
        p.error("--repeat must be between 1 and 8")
    mode = os.getenv("QWEN_MM22", "0")
    if mode not in ("0", "stream") or (args.record and mode != "0"):
        p.error("Record QWEN_MM22=0 first; compare with stream or 0")
    if args.record and args.record.exists():
        p.error("Choose a new reference path")
    if args.compare and not args.compare.is_file():
        p.error("Need a reference from --record")
    return args


def main():
    args = options()
    os.environ.setdefault("HCCL_DETERMINISTIC", "strict")
    if os.environ["HCCL_DETERMINISTIC"] != "strict":
        raise ValueError("Use HCCL_DETERMINISTIC=strict")
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Require TP4")
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

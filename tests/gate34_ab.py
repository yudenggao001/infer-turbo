"""S4, fixed flow and scheduling policy, one TP4 model. Compare only the Gate34 switch."""

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine import gate34
from qwen_engine.bench import CASES, read_inputs
from qwen_engine.graphs import capture
from qwen_engine.model import Model, Runner
from qwen_engine.scheduler import Dispatch
from tests.coalesce_ab import checked_trial
from tests.pack30_ab import vote
from tests.s4pack_ab import ORDERED, Drive, check_env, compare, score_and_keep
from tests.s4pack_replay import settings
from tests.stream_profile import continuous


def equal_bits(a, b):
    if (a.shape, a.dtype) != (b.shape, b.dtype):
        return False
    a, b = a.contiguous().cpu(), b.contiguous().cpu()
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


class Audit:
    """Check actual local activations, scales and downstream partials outside the timed replay."""

    def __init__(self, control, limit):
        self.control = control
        self.project = gate34.project
        self.limit = limit
        self.seen = set()
        self.failed = set()
        self.calls = 0

    def __call__(self, op, q, step, gate, down, rows, aligned):
        self.calls += 1
        key = (rows, q.size(0), aligned)
        if key in self.seen or (self.limit and len(self.seen) >= self.limit):
            return self.project(op, q, step, gate, down, rows, aligned)
        self.seen.add(key)
        import torch_npu

        y, codes, scales = op(q, gate.weight, gate.scale, step, False)
        result = self.project(lambda *args: (y, codes, scales), q, step, gate, down, rows, aligned)
        ref = self.control(q, gate.weight, gate.scale, step, 0)
        n = aligned if rows < aligned <= q.size(0) else rows
        x, s = torch_npu.npu_dynamic_quant(ref[:n], dst_type=torch.int8)
        partial = down.from_quant(x, s.reshape(-1), ref.dtype)
        if n > rows:
            partial[rows:].copy_(partial[rows - 1 : rows])
        for kind, got, want in (
            ("gate_bf16", y, ref),
            ("codes", codes[:n], x),
            ("scales", scales[:n], s.reshape(-1)),
            ("down_bf16", result, partial),
        ):
            if not equal_bits(got, want):
                self.failed.add(kind)
        return result


def configure(m, ops, mode):
    initial, refill, cap, burst, first, pair, pre = ORDERED[mode]
    os.environ.update(QWEN_DECODE_BURST=str(burst), QWEN_DECODE_FIRST_ROUNDS=str(first))
    for layer, op in ops:
        layer.prefill_qk = op if pre else None
    os.environ.update(settings("both" if pair else "hold"))
    os.environ.update(
        QWEN_COALESCE_ORDER=initial,
        QWEN_REFILL_ORDER=refill,
        QWEN_BURST_MAX_TOKENS=str(cap),
    )
    m.overlap_threshold = 4096


def replay(m, flow, lag, rows, warm, audit):
    n = CASES["S4"].concurrency
    driver = Drive(flow, lag)
    dispatch = Dispatch(Runner(m))
    dist.barrier()
    result = None
    with patch.object(gate34, "project", audit) if audit else nullcontext():
        if m.rank:
            dispatch.follow()
        else:
            try:
                continuous(dispatch.runner, warm, 20480, n)
                torch.npu.synchronize()
                result = checked_trial(dispatch, rows, 20480, "original", 0, 1, driver)
            finally:
                dispatch.stop()
    torch.npu.synchronize()
    dist.barrier()
    return result, driver


@torch.inference_mode()
def run(args, device):
    from tokenizers import Tokenizer

    check_env()
    digest, rows = read_inputs(args.inputs, "S4")
    flow_data = json.loads(args.flows.read_bytes())
    if digest != flow_data["input_sha256"]:
        raise ValueError("Frozen input digest mismatch")
    selected = args.rounds or list(range(1, len(flow_data["flows"]) + 1))
    if any(not 1 <= number <= len(flow_data["flows"]) for number in selected):
        raise ValueError("Invalid flow index")
    n = CASES["S4"].concurrency
    m = Model(
        args.model,
        device=device,
        slots=n,
        max_length=75808,
        kv_tokens=196608,
        draft=7,
        dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        gdn_backend="infer_ops",
    )
    if m.mtp_steps != 7 or m.expand or m.rs_prefill != "1" or not m.rs_down_pad:
        raise ValueError("Use S4 MTP7 with RS prefill and Down TP padding")
    capture(m, list(range(1, n + 1)))
    if any(("prefill_draft", i, 7) not in m.graphs for i in range(1, n + 1)):
        raise RuntimeError("Missing prefill suffix graph")
    ops = [
        (layer.attn, layer.attn.prefill_qk)
        for layer in m.layers
        if getattr(layer.attn, "prefill_qk", None) is not None
    ]
    if len(ops) != 16:
        raise ValueError("Enable QWEN_PREFILL_QK=1 for ordered replay")
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json")) if not m.rank else None
    warm = [{"prompt": r["prompt"][:32], "max_tokens": 8, "ignore_eos": True} for r in rows[:n]]
    for number in selected:
        flow = flow_data["flows"][number - 1]
        for mode in args.modes:
            configure(m, ops, mode)
            baseline = reference = shapes = None
            for gate in ("check", *args.gates):
                audit = Audit(m.gate34_pair.control, args.audit_shapes) if gate == "check" else None
                m.rs_gate34 = None if gate == "0" else m.gate34_pair.candidate
                result, driver = replay(m, flow, args.lag, rows, warm, audit)
                if audit is not None:
                    if audit.failed:
                        print(
                            json.dumps({"rank": m.rank, "mismatch": sorted(audit.failed)}),
                            flush=True,
                        )
                    vote(
                        m,
                        not audit.seen or bool(audit.failed),
                        "Gate34 activation/Down audit failed",
                    )
                bad = False
                if not m.rank:
                    samples, prior, stats = score_and_keep(rows, tokenizer, result, reference)
                    shape = (stats["prefill_shapes_sha256"], stats["decode_calls_by_batch"])
                    if reference is None:
                        baseline, reference, shapes = samples, prior, shape
                    changed = compare(baseline, samples)
                    bad = (
                        shape != shapes
                        or stats["matching_requests"] != len(rows)
                        or changed["different_finish"] != 0
                        or changed["first_changed_position"] is not None
                    )
                    status = {
                        "case": "S4",
                        "mode": mode,
                        "gate": gate,
                        "flow": number,
                        "lag": args.lag,
                        "data_sha256": digest,
                        "same_output_finish_and_shapes": not bad,
                    }
                    if audit is not None:
                        status.update(
                            gate34_calls=audit.calls,
                            checked_shapes=sorted(audit.seen),
                            all_ranks_bitwise=True,
                            timing_excluded=True,
                        )
                    else:
                        status.update(stats, **driver.extra, **changed)
                    print(json.dumps(status), flush=True)
                vote(m, bad, "Gate16/Gate34 output, finish or schedule mismatch")


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "inputs", "flows"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--ordered", action="store_true", required=True)
    p.add_argument("--modes", choices=ORDERED, nargs="+", default=["control", "fair"])
    p.add_argument("--rounds", type=int, nargs="+")
    p.add_argument("--lag", type=int, choices=(0, 1), default=1)
    p.add_argument("--gates", choices=("0", "1"), nargs="+", default=["0", "1", "0"])
    p.add_argument(
        "--audit-shapes", type=int, default=3, help="First unique shapes per policy, 0 for all"
    )
    args = p.parse_args(argv)
    if set(args.gates) != {"0", "1"} or args.audit_shapes < 0:
        p.error("Supply both 0 and 1 gates and a nonnegative audit-shapes value")
    return args


def main():
    args = options()
    if os.getenv("QWEN_GATE34") != "1" or os.getenv("HCCL_DETERMINISTIC") != "strict":
        raise ValueError("Use QWEN_GATE34=1 and HCCL_DETERMINISTIC=strict")
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Use TP4")
        run(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

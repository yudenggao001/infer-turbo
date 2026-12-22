"""S4 TP4 direct attention output tails and raw W8A8, KV-dependent hidden parity."""

import argparse
import json
import os
from contextlib import ExitStack
from itertools import accumulate, chain
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine import rs_prefill as rs
from qwen_engine.attention import Attention, Batch
from qwen_engine.model import Model
from qwen_engine.rs_prefill import _Half
from tests.gdn_pad_ab import cases


def compare(model, prompts, repeat):
    sizes = list(map(len, prompts))
    rows = list(reversed(range(len(prompts))))
    ids = torch.tensor([list(chain.from_iterable(prompts))], device=model.device, dtype=torch.long)
    ends = torch.tensor(list(accumulate(sizes)), device=model.device, dtype=torch.long) - 1
    norms = {id(layer.post) for layer in model.layers if isinstance(layer.attn, Attention)}
    submit = _Half.submit
    partial = rs._attention_partial
    modes = ("copy", "direct")
    samples = {m: [] for m in modes}
    fields = ("hidden", "next_hidden", "top1", "next_top1")

    def run(mode, ref=None, audit=False):
        direct = mode == "direct"
        model.rs_attn_pad = direct
        current = Batch(
            model.layout,
            ids,
            rows,
            [0] * len(rows),
            prefill=True,
            lengths=sizes if len(sizes) > 1 else None,
        )
        errors = []
        count = volume = checked = 0

        def checked_partial(proj, out, gate, pad):
            nonlocal checked
            checked += 1
            inputs = []
            original = proj.from_quant

            def capture_quant(q, step, dtype):
                inputs.append((q, step))
                return original(q, step, dtype)

            with patch.object(proj, "from_quant", capture_quant):
                expected = proj((out * gate.sigmoid()).flatten(-2)).view(-1, 5120)
                value = partial(proj, out, gate, pad)
            if len(inputs) != 2:
                raise AssertionError("Packed projection was not exercised")
            (q0, step0), (q1, step1) = inputs
            n = expected.size(0)
            errors.extend(
                [
                    (q0 != q1[:n]).any().int(),
                    (step0.view(torch.int32) != step1[:n].view(torch.int32)).any().int(),
                    (expected.view(torch.int16) != value[:n].view(torch.int16)).any().int(),
                    (~torch.isfinite(value)).any().int(),
                ]
            )
            return value

        def traced(h, data, norm, following=None):
            nonlocal count, volume
            submit(h, data, norm, following)
            if id(norm) in norms and h.pad and 2048 <= h.batch.ids.numel() <= 10240:
                n = h.batch.ids.numel()
                buf = h.partial
                count += 1
                volume += n * buf.size(1) * buf.element_size()
                invalid = (data.data_ptr() == buf.data_ptr()) != direct
                invalid |= data.numel() != (n + (h.pad if direct else 0)) * buf.size(1)
                bad = (buf[n:].view(torch.int16) != buf[n - 1 : n].view(torch.int16)).any()
                errors.append(bad.int() + int(invalid))

        with ExitStack() as hooks:
            if audit:
                hooks.enter_context(patch.object(_Half, "submit", traced))
                hooks.enter_context(patch.object(rs, "_attention_partial", checked_partial))
            dist.barrier()
            torch.npu.synchronize()
            start = perf_counter()
            hidden = model.forward(current)
            torch.npu.synchronize()
            elapsed = torch.tensor([(perf_counter() - start) * 1000], device=model.device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        if audit:
            failed = torch.tensor(
                [int(not count or checked != count * int(direct))],
                device=model.device,
                dtype=torch.int32,
            )
            if errors:
                failed += torch.stack(errors).sum().int()
            dist.all_reduce(failed)
            if failed.item():
                raise AssertionError("Expected direct RS input and exact tail replicas")
        if hidden.shape[:2] != ids.shape:
            raise AssertionError("TP padding escaped from RS")
        top = model.top1(hidden.index_select(1, ends).transpose(0, 1).contiguous())
        feed = top if ref is None else ref[2]
        nxt = model.forward(Batch(model.layout, feed, rows, sizes))
        outputs = (hidden, nxt, top, model.top1(nxt))
        if ref is not None:
            bad = torch.stack(
                [
                    (a.view(torch.int16) != b.view(torch.int16)).any().int()
                    if a.dtype == torch.bfloat16
                    else (a != b).any().int()
                    for a, b in zip(outputs, ref, strict=True)
                ]
            )
            bad[0] += (~torch.isfinite(hidden)).any().int()
            bad[1] += (~torch.isfinite(nxt)).any().int()
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if bad.any().item():
                raise AssertionError(
                    f"{mode} failed {dict(zip(fields, bad.tolist(), strict=True))}"
                )
        return elapsed.item(), outputs, count, volume

    _, reference, count, volume = run("copy", audit=True)
    _, _, direct_count, direct_volume = run("direct", reference, audit=True)
    if (count, volume) != (direct_count, direct_volume):
        raise AssertionError("Inconsistent eligible projections")
    for turn in range(repeat):
        for mode in modes if turn % 2 == 0 else reversed(modes):
            samples[mode].append(run(mode, reference)[0])
    ms = {k: median(v) for k, v in samples.items()}
    savings = [a - b for a, b in zip(*samples.values(), strict=True)]
    return {
        "layers": len(model.layers),
        "checked_q_scale_output": direct_count,
        "saved_paired_ms": savings,
        "median_saved_paired_ms": median(savings),
        "eliminated_cats": count,
        "avoided_copy_mib": volume / 2**20,
        "samples_ms": samples,
        "median_ms": ms,
        "prefill_saving_pct": 100 * (1 - ms["direct"] / ms["copy"]),
        "bitwise_match": dict.fromkeys(fields, True),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--layers", type=int, choices=(4, 8, 16, 32, 64), default=64)
    parser.add_argument("--mtp", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.repeat <= 20 or not 0 <= args.layers <= 64:
        parser.error("Invalid repeats or layer limit")
    with (args.inputs / "longbench24.jsonl").open(encoding="utf8") as f:
        workload = cases([json.loads(line)["prompt"] for line in f])
    os.environ.update(
        HCCL_DETERMINISTIC="strict",
        QWEN_W8A8_PACKED="1",
        QWEN_OVERLAP_MIN_TOKENS="4096",
        QWEN_OVERLAP_SERIAL="0",
        QWEN_OVERLAP_TILE="1",
        QWEN_PREFILL_QUANT="1",
        QWEN_RS_PREFILL="1",
        QWEN_RS_GATE_PAD="1",
        QWEN_RS_DOWN_PAD="1",
        QWEN_RS_GDN_PAD="1",
        QWEN_RS_ATTN_PAD="0",
        QWEN_RS_THREE_MIN="12288",
        QWEN_PREFILL_QK="1",
        QWEN_GATE16="div",
        QWEN_QKV17="1",
        QWEN_GDN_FRESH="1",
        QWEN_P2P_PREFILL="1",
    )
    os.environ.setdefault("QWEN_RS_WINDOW", "16384")
    os.environ.setdefault("QWEN_RS_ORDER", "wave")
    os.environ.setdefault("QWEN_GDN_GROUP_TOKENS", "10240")
    import torch_npu  # noqa: F401

    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group(backend="hccl")
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Requires TP4")
        model = Model(
            args.model,
            device=device,
            slots=8,
            max_length=75808,
            dtype=torch.bfloat16,
            ssm_dtype=torch.bfloat16,
            kv_tokens=196608,
            gdn_backend="infer_ops",
            draft=args.mtp,
        )
        if args.layers:
            model.layers = model.layers[: args.layers]
        table = model.layout.blocks
        from tests.prime_ab import page_table

        table.copy_(page_table(model.layout, 20480))
        for name, prompts in workload:
            result = compare(model, prompts, args.repeat)
            if not model.rank:
                print(json.dumps({"case": name, **result}), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

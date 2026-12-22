"""One 27B TP4 shard, synthetic BF16 inputs, no distributed group required."""

import argparse
import json
from statistics import median

import torch

from qwen_engine.gdn import _prefill_groups, gdn


@torch.inference_mode()
def compare(args, sizes, device):
    # 4 key heads, 12 value heads. Exercise non-monotonic physical slots,
    # stale state, fresh and continued prompts, and a following MTP packet.
    heads, channels, width = 12, 2560, 8
    batch, total = len(sizes), sum(sizes)

    def noise(*shape):
        return (torch.randn(*shape, device=device) * 0.125).bfloat16()

    def projections(b, n):
        return (
            noise(b, n, channels),
            noise(b, n, heads * 128),
            noise(b, n, heads),
            noise(b, n, heads),
        )

    inputs = projections(1, total)
    next_packet = projections(batch, width)
    weights = (noise(channels, 1, 4), noise(heads).float(), noise(heads).float(), noise(128))
    pages = torch.arange(batch * width, dtype=torch.int32).view(batch, width).flip(0).to(device)
    slots = pages[:, 0].contiguous()
    reads = slots.clone()
    reads[0] = -1
    accepted = torch.ones(batch, dtype=torch.int32, device=device)
    conv = noise(batch * width, width + 2, channels)
    state = noise(batch * width, heads, 128, 128)
    pristine = (conv.clone(), state.clone())

    def reset():
        conv.copy_(pristine[0])
        state.copy_(pristine[1])

    def prefill(limit):
        return gdn(
            *inputs,
            *weights,
            conv,
            state,
            slots,
            backend="infer_ops",
            sizes=sizes,
            read_pages=reads,
            group_tokens=limit,
        )

    def snapshot(limit):
        reset()
        out = prefill(limit)
        result = [out, conv.clone(), state.clone()]
        result.append(
            gdn(*next_packet, *weights, conv, state, pages, accepted=accepted, backend="infer_ops")
        )
        return [*result, conv.clone(), state.clone()]

    limits = (8192, args.limit)
    reference, actual = map(snapshot, limits)
    names = ("output", "conv", "ssm", "verify", "verify_conv", "verify_ssm")
    diffs = {name: int((a != b).sum()) for name, a, b in zip(names, actual, reference, strict=True)}
    finite = all(bool(torch.isfinite(t).all()) for t in actual)
    samples = {str(limit): [] for limit in limits}
    for turn in range(args.repeat + 1):
        for limit in limits if turn % 2 == 0 else reversed(limits):
            reset()
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                prefill(limit)
            end.record()
            torch.npu.synchronize()
            if turn:
                samples[str(limit)].append(start.elapsed_time(end) / args.iters)
    print(
        json.dumps(
            {
                "sizes": sizes,
                "fields_mismatched": diffs,
                "finite": finite,
                "launches": [len(_prefill_groups("cpu", 0, sizes, limit)) for limit in limits],
                "samples_ms": samples,
                "median_ms": {k: median(v) for k, v in samples.items()},
            }
        ),
        flush=True,
    )
    return finite and not any(diffs.values())


def main():
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--limit", type=int, default=10240)
    parser.add_argument("--repeat", type=int, choices=range(1, 21), default=5)
    parser.add_argument("--iters", type=int, choices=range(1, 101), default=10)
    args = parser.parse_args()
    if args.limit < 10240:
        parser.error("use --limit >= 10240 for these test shapes")
    device = torch.device("npu", args.device)
    torch.npu.set_device(device)
    torch.manual_seed(312)
    results = [
        compare(args, sizes, device)
        for sizes in ((5120, 5120), (4109, 6131), (3001, 1533, 5149), (10240,))
    ]
    if not all(results):
        raise AssertionError("Grouped prefill changed outputs or state")


if __name__ == "__main__":
    main()

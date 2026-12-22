"""Measure target-only FIA on shuffled paged KV against a common row layout.

Run on one 910B4 with torch_npu. --full also scans all 128 offsets.
The reference computes one query per logical sequence with its exact KV bound.
All comparisons use original BF16 values. No measured padding counts as output.
"""

import json
from argparse import ArgumentParser
from statistics import median

import torch

HEADS, DIM, BLOCK = 6, 256, 128


def emit(**data):
    print(json.dumps(data), flush=True)


def fixture(device, b, w, maximum, seed, shuffled):
    rng = torch.Generator().manual_seed(seed)
    stride = max(129, (maximum + w + 127) // 128)
    table = torch.zeros(b, max(593, stride), dtype=torch.int32)
    count = max(b * stride, 1152)
    pages = torch.randperm(count, generator=rng) if shuffled else torch.arange(count)
    table[:, :stride] = pages[: b * stride].view(b, stride)

    def random(*shape):
        return torch.randn(*shape, generator=rng).bfloat16().to(device)

    return (
        random(b, w, HEADS, DIM),
        random(count, BLOCK, DIM),
        random(count, BLOCK, DIM),
        table.to(device),
        torch.ones(2048, 2048, device=device, dtype=torch.bool).triu_(1),
    )


def time_graph(plan, starts, args, include_table):
    stream = torch.npu.current_stream()
    for _ in range(2):
        plan.run(starts, include_table)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        out = plan.run(starts, include_table)
    graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(args.repeat):
        a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        a.record()
        for _ in range(args.iters):
            graph.replay()
        b.record()
        b.synchronize()
        samples.append(1000 * a.elapsed_time(b) / args.iters)
    return out.cpu(), {"median_us": median(samples), "samples_us": samples}


class Fixed:
    def __init__(self, data, total, tail, width):
        self.q, self.k, self.v, table, self.mask = data
        self.batch, self.width = self.q.shape[:2]
        self.step = width
        self.repeats = self.width // width
        n = self.batch * self.repeats
        self.tail = tail
        self.extra = max(total - n, 0)
        self.table = table.repeat_interleave(self.repeats, dim=0) if self.repeats > 1 else table
        if self.extra:
            self.table = torch.cat((self.table, self.table[:1].expand(self.extra, -1)), 0)
        self.zeros = self.q.new_zeros(self.extra * tail, 6, 256)
        self.cumulative = list(range(width, n * width + 1, width)) + [
            n * width + (i + 1) * tail for i in range(self.extra)
        ]

    def run(self, starts, include_table=False):
        import torch_npu

        real = self.q.flatten(0, 1).contiguous()
        q = torch.cat((real, self.zeros)) if self.zeros.numel() else real
        kv = [s + i for s in starts for i in range(self.step, self.width + 1, self.step)] + [
            self.tail
        ] * self.extra
        out = torch_npu.npu_fused_infer_attention_score(
            q,
            self.k,
            self.v,
            block_table=self.table,
            block_size=128,
            input_layout="TND",
            actual_seq_lengths=self.cumulative,
            actual_seq_lengths_kv=kv,
            atten_mask=self.mask if self.step > 1 else None,
            sparse_mode=3 if self.step > 1 else 0,
            num_heads=6,
            num_key_value_heads=1,
            scale=1 / 16,
        )[0]
        return out[: real.size(0)].view_as(self.q)


@torch.inference_mode()
def main():
    import torch_npu  # noqa: F401

    p = ArgumentParser()
    p.add_argument("--tail", type=int, choices=[0, 1], default=0)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--short", action="store_true")
    p.add_argument("--full", action="store_true")
    p.add_argument(
        "--sizes", type=int, choices=range(1, 9), nargs="+", default=[4, 1, 8, 2, 3, 5, 6, 7]
    )
    p.add_argument("--totals", type=int, nargs="+", default=[0, 20])
    args = p.parse_args()
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(2)
    with torch.npu.stream(torch.npu.Stream()):
        for n in args.sizes:
            d = fixture("npu:0", n, 16, 23808, 517, True)
            original = [8235, 8296, 8239, 8279, 149, 20480, 8476, 9908][:n]
            many = [
                original,
                [s + 1 for s in original],
                [20480] * n,
                [8294] * n,
                [127] * n,
                [12453] * n,
                [16354] * n,
            ]
            if args.full:
                many.extend([[s + i for s in original] for i in range(2, 130)])
            ref = Fixed(d, 20, 1, 1)
            refs = [ref.run(x) for x in many]
            for w, step in ((16, 16), (16, 8), (8, 8), (16, 4), (1, 1)):
                if args.short and (w, step) not in [(16, 16), (1, 1)]:
                    continue
                sample = (d[0][:, :w].contiguous(), *d[1:])
                for total in args.totals:
                    if total and n * w // step >= total:
                        continue
                    plan = Fixed(sample, total, args.tail, step)
                    t1 = 0
                    results = [(plan.run(x) != v[:, :w]).sum() for x, v in zip(many, refs)]
                    diffs = torch.stack(results).tolist()
                    if not args.full:
                        replay, t = time_graph(plan, original, args, False)
                        if not torch.equal(replay, plan.run(original).cpu()):
                            raise AssertionError("Graph replay changed FIA output")
                        t1 = t["median_us"]
                    emit(
                        n=n,
                        w=w,
                        step=step,
                        total=total,
                        tail=args.tail,
                        us=round(t1, 2),
                        bad=sum(diffs),
                        miss=sum(1 for x in diffs if x),
                        first=diffs[:7],
                    )


if __name__ == "__main__":
    main()

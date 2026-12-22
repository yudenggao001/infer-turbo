"""W8A8 projection timing across exact Qwen3.6 TP4 local shapes."""

import json
import statistics

import torch
import torch_npu
from infer_ops.ops.quant import pack_w8a8_weight, w8a8_quant_matmul


def capture(f):
    f()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.current_stream()):
        y = f()
    graph.replay()
    torch.npu.synchronize()
    return graph, y


def timing(g, n):
    a = torch.npu.Event(enable_timing=True)
    b = torch.npu.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        g.replay()
    b.record()
    torch.npu.synchronize()
    return 1000 * a.elapsed_time(b) / n


@torch.inference_mode()
def trial(k, n, dev):
    w = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=dev)
    step = torch.linspace(0.0001, 0.001, n, dtype=torch.bfloat16, device=dev)
    nz = torch_npu.npu_format_cast(w.T.contiguous(), 29)
    custom = pack_w8a8_weight(w)
    for m in (1, 6, 24, 48, 136, 4096, 8192):
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        q, s = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
        g0, y0 = capture(
            lambda q=q, s=s: torch_npu.npu_quant_matmul(
                q, nz, step, pertoken_scale=s, output_dtype=torch.bfloat16
            )
        )
        g1, y1 = capture(lambda q=q, s=s: w8a8_quant_matmul(q, custom, step, s))
        reps = 8 if m > 512 else 40
        r = [(timing(g0, reps), timing(g1, reps)) for _ in range(3)]
        base, alt = [statistics.median(t) for t in zip(*r)]
        print(
            json.dumps(
                {
                    "k": k,
                    "n": n,
                    "m": m,
                    "nz_us": base,
                    "packed_us": alt,
                    "diff": int((y0 != y1).sum()),
                    "max_abs": float((y0 - y1).abs().max()),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    dev = "npu:0"
    torch.npu.set_device(dev)
    torch.npu.config.allow_internal_format = True
    stream = torch.npu.Stream()
    torch.manual_seed(17)
    with torch.npu.stream(stream):
        for k, n in [(5120, 8704), (4352, 5120), (5120, 4096), (5120, 3584), (1536, 5120)]:
            trial(k, n, dev)

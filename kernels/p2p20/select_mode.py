# SPDX-License-Identifier: Apache-2.0
"""Single-card bitwise checks of the actual P2P20 quantizer. No model needed."""

import argparse
import json
from pathlib import Path

import p2p20
import torch
from quant_probe import stimulus


def inputs():
    rng = torch.Generator().manual_seed(238)
    x = stimulus()
    # Shift exponents without changing the mantissas or BF16 midpoint cases.
    yield "mantissa", x
    yield (
        "exponents",
        (x.float() * (2.0 ** (torch.arange(128) % 33 - 16))[:, None]).bfloat16(),
    )
    for m in (8, 16, 24, 32, 64, 96, 128):
        t = torch.randn(m, 5120, generator=rng)
        t[0] = 0
        t[1, ::2] = 0
        t[2].fill_(1)
        yield f"random{m}", t.bfloat16()
    t = torch.zeros(8, 5120)
    t[:, 0] = torch.tensor([0.0, 1e-37, 1e-32, 1e-28, 1e-20, 1e-12, 1e-7, 1])
    yield "tiny", t.bfloat16()


def count(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        raise AssertionError((a.dtype, b.dtype, a.shape, b.shape))
    view = torch.int32 if a.dtype == torch.float32 else torch.int8
    return int((a.contiguous().view(view) != b.contiguous().view(view)).sum())


def eval_modes(device, names, *, trace):
    import torch_npu

    candidates = list(names)
    checked = {}
    for case, x in inputs():
        if not candidates:
            break
        data = x.to(device)
        ref = torch_npu.npu_dynamic_quant(data, dst_type=torch.int8)
        q, step = ref[0].cpu(), ref[1].cpu().view(-1)
        failures = {}
        for key in candidates:
            a, b = p2p20.probe(data, key)
            diff = [count(q, a.cpu()), count(step, b.cpu())]
            if any(diff):
                failures[key] = diff
        checked[case] = failures
        candidates = [k for k in candidates if k not in failures]
        best = sorted(failures.items(), key=lambda t: (sum(t[1]), t[0]))[:3]
        print(
            json.dumps(
                {
                    "case": case,
                    "matched": len(candidates),
                    "fewest_mismatches": best,
                    "diff_columns": ["int8", "scale_fp32"],
                    **({"rejected": failures} if trace else {}),
                }
            ),
            flush=True,
        )
    return candidates, checked


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--modes", nargs="+", default=list(p2p20.MODES))
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(k not in p2p20.MODES for k in args.modes):
        parser.error("Invalid quantizer mode")
    import torch_npu

    torch.set_num_threads(2)
    device = torch.device("npu", args.device)
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    candidates, checked = eval_modes(device, args.modes, trace=args.trace)
    report = {
        "matched": candidates,
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
    }
    print(json.dumps(report), flush=True)
    if args.output:
        args.output.write_text(
            json.dumps({**report, "rejected": checked}, indent=2) + "\n",
            encoding="utf8",
        )
    if not candidates:
        raise SystemExit("No variant matched all rows and edges. Leave P2P20 disabled.")


if __name__ == "__main__":
    main()

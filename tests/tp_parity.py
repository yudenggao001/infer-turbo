"""Check whether TP reductions change when the same rows are verified together."""

import argparse
import json
import os

import torch
import torch.distributed as dist


def check_batch(x):
    """Two layouts of exactly the same local projection outputs."""
    together = x.clone()
    dist.all_reduce(together)
    by_position = []
    for column in x.unbind(1):
        col = column.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(col)
        by_position.append(col)
    reference = torch.stack(by_position, 1)
    different = (reference != together).sum()
    dist.all_reduce(different, op=dist.ReduceOp.MAX)
    return int(different)


def main():
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--widths", type=int, nargs="+", default=[6, 17])
    args = parser.parse_args()
    dev = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(dev)
    dist.init_process_group(backend="hccl")
    try:
        rng = torch.Generator().manual_seed(167 + dist.get_rank())
        errors = {}
        for width in args.widths:
            for batch in range(1, 9):
                src = torch.randn(batch, width, args.hidden, generator=rng)
                count = check_batch(src.to(dev, torch.bfloat16))
                errors[f"B{batch}x{width}"] = count
        if not dist.get_rank():
            print(json.dumps({"mode": os.getenv("HCCL_DETERMINISTIC"), "differences": errors}))
        if any(errors.values()):
            raise AssertionError("BF16 AllReduce depends on verification width")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Diagnostic-only operator width controls for precision17.py.

Append --test fia --tile 8, --test ab --tile 1, etc. Defaults leave
all operators unchanged. No operator is modified outside this process.
"""

import argparse
import sys
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from qwen_engine.attention import Attention, Delta
from qwen_engine.p2p import DecodeRings
from qwen_engine.weights import Projection
from tests import precision17


def cat_packets(fn, x, width):
    return torch.cat([fn(part.contiguous()) for part in x.split(width, 1)], dim=1)


def collect_rows(op, r, delta, x, norm, tile, **kwargs):
    results = []
    b, w = x.shape[:2]
    for d, h in zip(delta.split(tile, 1), x.split(tile, 1), strict=True):
        result = op(r, d.contiguous(), h.contiguous(), norm, **kwargs)
        results.append([v.reshape(b, h.size(1), -1) for v in result])
    joined = [torch.cat(seq, 1) for seq in zip(*results, strict=True)]
    if len(joined) == 2:
        return tuple(joined)
    return (joined[0].reshape(b * w, -1), joined[1].reshape(-1), *joined[2:])


@contextmanager
def control(model, n, flags, tile):
    original_fia, original_ab = Attention._ascend, Delta.project_ab
    original_proj = Projection.__call__
    orig_reduce, orig_rq = DecodeRings.reduce, DecodeRings.reduce_quant
    selected = set()
    if "head" in flags:
        selected.add(id(model.head))
    if "out" in flags:
        selected.update(
            id(layer.attn.output) for layer in model.layers if isinstance(layer.attn, Delta)
        )
    norms = {id(x) for layer in model.layers for x in (layer.pre, layer.post)} | {id(model.norm)}

    def fits(x):
        return x.ndim == 3 and x.size(0) == n and tile < x.size(1) <= 16

    def fia(a, q, b, trim=None):
        if trim is not None or b.accepted is None or q.size(1) <= tile:
            return original_fia(a, q, b, trim)
        w = q.size(1)
        return torch.cat(
            [
                original_fia(a, q[:, i : i + tile], b, trim=max(w - i - tile, 0))
                for i in range(0, w, tile)
            ],
            1,
        )

    def ab(a, x, b):
        if b.accepted is None or not fits(x):
            return original_ab(a, x, b)
        return cat_packets(a.ab, x, tile)

    def projection(p, x):
        if id(p) not in selected or not fits(x):
            return original_proj(p, x)
        if p.scale is not None:
            raise ValueError("Only test floating projections with this control")
        return cat_packets(lambda t: original_proj(p, t), x, tile)

    def reduced(r, delta, x, norm):
        if id(norm) in norms and fits(x):
            return collect_rows(orig_reduce, r, delta, x, norm, tile)
        return orig_reduce(r, delta, x, norm)

    def reduced_quant(r, delta, x, norm, *, dual=False):
        if id(norm) in norms and fits(x):
            return collect_rows(orig_rq, r, delta, x, norm, tile, dual=dual)
        return orig_rq(r, delta, x, norm, dual=dual)

    with ExitStack() as stack:
        if "fia" in flags:
            stack.enter_context(patch.object(Attention, "_ascend", fia))
        if "ab" in flags:
            stack.enter_context(patch.object(Delta, "project_ab", ab))
        if selected:
            stack.enter_context(patch.object(Projection, "__call__", projection))
        if "p2p" in flags:
            stack.enter_context(patch.object(DecodeRings, "reduce", reduced))
            stack.enter_context(patch.object(DecodeRings, "reduce_quant", reduced_quant))
        yield


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(
        "--test",
        choices=["fia", "ab", "head", "out", "p2p"],
        action="append",
        required=True,
    )
    p.add_argument("--tile", type=int, choices=[1, 2, 4, 8], default=1)
    parsed, rest = p.parse_known_args()
    sys.argv[1:] = rest
    inspect = precision17.inspect

    def run(args, m, prompts):
        if not m.rank:
            precision17.emit(phase="trial", controls=parsed.test, tile=parsed.tile)
        with control(m, args.batch, parsed.test, parsed.tile):
            inspect(args, m, prompts)

    with patch.object(precision17, "inspect", run):
        precision17.main()


if __name__ == "__main__":
    main()

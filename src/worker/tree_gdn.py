# SPDX-License-Identifier: Apache-2.0
"""A single-level transaction on the paged xllm_ops MegaGDN banks."""
import torch


def read_pages(pages, accepted, size):
    if not pages or len(pages) != len(accepted):
        raise ValueError("invalid cache batch")
    flat = [p for row in pages for p in row]
    if len(set(flat)) != len(flat) or min(flat) <= 0 or max(flat) >= size:
        raise ValueError("overlapping, null or out-of-range GDN pages")
    if any(len(row) != 6 or not 1 <= a <= 6 for row, a in zip(pages, accepted)):
        raise ValueError("expected six GDN slots per request")
    return [(row[0], row[a - 1]) for row, a in zip(pages, accepted)]


class Journal:
    """Snapshot only the state read by the next graph. Write-only slots are
    overwritten by the final replay. Never materialize a full strided bank.
    """
    def __init__(self, layers, capacity):
        self.layers = layers
        self.buffers = []
        for _, (conv, ssm) in layers:
            assert conv.shape[0] == ssm.shape[0]
            assert conv.ndim == 3 and ssm.ndim == 4
            assert conv[0].is_contiguous() and ssm[0].is_contiguous()
            self.buffers.append(tuple(x.new_empty((capacity, *x.shape[1:])) for x in (conv, ssm)))
        self.moves = []

    def snapshot(self, metadata, n):
        self.moves.clear()
        mappings = {}
        for (name, (conv, ssm)), (cbuf, sbuf) in zip(self.layers, self.buffers):
            spec = metadata[name].spec_decode_metadata.spec_causal_conv1d
            key = (spec.cache_indices.data_ptr(), spec.num_accepted_tokens.data_ptr(), conv.size(0))
            if key not in mappings:
                pages = spec.cache_indices[:n].reshape(n, -1).cpu().tolist()
                acc = spec.num_accepted_tokens[:n].reshape(-1).cpu().tolist()
                mappings[key] = read_pages(pages, acc, conv.size(0))
            for i, (c, s) in enumerate(mappings[key]):
                self.moves.extend(((conv[c], cbuf[i]), (ssm[s], sbuf[i])))
        for src, dst in self.moves:
            dst.copy_(src)

    def restore(self):
        for dst, src in self.moves:
            dst.copy_(src)

    def audit(self):
        # Used only during startup qualification, not part of the timed path.
        return torch.cat([src.view(-1) for src, _ in self.moves])

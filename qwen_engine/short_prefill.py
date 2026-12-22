"""Exact-width prefill graphs for fresh singleton prompts on Ascend."""

import os
from time import perf_counter

import torch

from .attention import Batch
from .gdn import _prefill_groups, _provider


def configured_widths():
    value = os.getenv("QWEN_SHORT_RANGE", "0")
    if value == "0":
        return range(0)
    try:
        low, high = map(int, value.split("-"))
        if 2 <= low <= high <= 256:
            return range(low, high + 1)
    except ValueError:
        pass
    raise ValueError("QWEN_SHORT_RANGE expects 0 or an inclusive range in 2..256")


class ShortGraph:
    """The model sees exactly one real sequence and its exact token count.

    No query padding, virtual sequence or extra KV pages are needed. Capture
    runs before admission, while the first KV and GDN pages are scratch. Only
    the target tower is captured. Output is consumed on the inference stream
    before another prefill graph reuses the shared pool.
    """

    def __init__(self, model, width, stream, pool, get_ws):
        layout = model.layout
        self.stream = stream
        ids = torch.zeros(1, width, device=model.device, dtype=torch.long)
        self.b = Batch(layout, ids, [0], [0], prefill=True)
        # Temporary contiguous warmup pages. Batch owns its table and this
        # never mutates the page allocator or the source table.
        count = (width + layout.block - 1) // layout.block
        self.b.block_table[0, :count].copy_(layout.steps[:count])
        self.b.offsets.copy_(layout.steps[:width])
        model.forward(self.b)
        torch.npu.synchronize()
        # The extension consumes raw pointers. Keep both the provider buffer
        # and the exact cu_seqlens from the bounded cache alive after eviction.
        self.workspace = get_ws(ids.device)
        # Pass the budget positionally just as _mega does. Omitting even a
        # default argument creates a distinct lru_cache entry, which would keep
        # the wrong cu_seqlens alive when other widths evict the captured one.
        self.groups = _prefill_groups(
            ids.device, stream.npu_stream, (width,), layout.gdn_group_tokens
        )
        self.graph = torch.npu.NPUGraph()
        # FIA lengths are constant for a fresh request at a fixed width. The
        # regular FIA call can be recorded without dynamic graph task updates.
        with torch.npu.graph(self.graph, pool=pool, stream=stream):
            self.result = model.forward(self.b)

    def replay(self, src):
        if (
            not src.prefill
            or src.sizes is not None
            or src.accepted is not None
            or list(src.starts) != [0]
            or src.ids.shape != self.b.ids.shape
        ):
            raise ValueError("Exact prefill needs one fresh prompt of the captured width")
        # RoPE, query and KV lengths are determined by the exact prompt width.
        # Both GDN's zeroing index and the page used for its update can change.
        for field in ("ids", "offsets", "block_table", "pages", "fresh"):
            getattr(self.b, field).copy_(getattr(src, field))
        self.graph.replay()
        return self.result


def capture_short(model, stream):
    widths = configured_widths()
    if not widths:
        return
    if not model.layout.pooled:
        raise ValueError("QWEN_SHORT_RANGE requires paged KV")
    if widths[-1] > model.max_length:
        raise ValueError("QWEN_SHORT_RANGE exceeds --max-length")
    if any(0 < n <= widths[-1] for n in (model.sequence_threshold, model.overlap_threshold)):
        raise ValueError("Short prefill range overlaps parallel prefill thresholds")
    get_ws = getattr(_provider(True), "_get_prefill_ws", None)
    if not callable(get_ws):
        raise TypeError("QWEN_SHORT_RANGE needs stable MegaGDN prefill workspaces")
    # Capture in descending order for reuse of intermediate allocations.
    pool = torch.npu.graph_pool_handle()
    start = perf_counter()
    before = torch.npu.memory_allocated()
    for width in reversed(widths):
        model.graphs["short", 1, width] = ShortGraph(model, width, stream, pool, get_ws)
    torch.npu.synchronize()
    if not model.rank:
        mib = (torch.npu.memory_allocated() - before) / 2**20
        print(
            f"Captured {len(widths)} singleton prefill graphs for {widths[0]}..{widths[-1]} "
            f"in {perf_counter() - start:.2f}s, extra allocated {mib:.2f} MiB",
            flush=True,
        )

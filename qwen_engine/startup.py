"""Collect initialization garbage before a worker accepts its first request."""

import gc
from time import perf_counter


def startup_collection(mode, rank):
    """Leave GC thresholds, frozen objects and normal cycle collection intact."""
    if mode == "off":
        return
    if mode != "collect":
        raise ValueError("QWEN_GC_STARTUP must be off or collect")
    start = perf_counter()
    gc.collect(2)
    ms = 1000 * (perf_counter() - start)
    print(f"Startup GC rank={rank} mode={mode} elapsed_ms={ms:.3f}", flush=True)

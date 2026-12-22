"""Host settings for the serving loop."""

import gc
import os
from contextlib import contextmanager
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


def rank_mask(spec, rank, world, allowed):
    """One inclusive range per local TP worker. Never broaden its initial mask."""
    pairs = spec.split(",")
    if len(pairs) != world or not 0 <= rank < world:
        raise ValueError("QWEN_DISPATCH_CPUS needs one range per TP rank")
    ranges = []
    for item in pairs:
        lo, sep, hi = item.partition("-")
        if not sep or not lo.isdecimal() or not hi.isdecimal():
            raise ValueError("QWEN_DISPATCH_CPUS expects inclusive ranges such as 0-7,8-15")
        a, b = int(lo), int(hi)
        if a > b or any(a <= right and left <= b for left, right in ranges):
            raise ValueError("QWEN_DISPATCH_CPUS needs nonempty, disjoint ranges")
        ranges.append((a, b))
    a, b = ranges[rank]
    chosen = {n for n in allowed if a <= n <= b}
    if len(chosen) != b - a + 1:
        raise ValueError(f"QWEN_DISPATCH_CPUS range {a}-{b} unavailable for rank {rank}")
    return chosen


@contextmanager
def _rank_cpus(rank, world, label):
    spec = os.getenv("QWEN_DISPATCH_CPUS")
    if not spec:
        yield
        return
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("QWEN_DISPATCH_CPUS requires Linux CPU affinity support")
    original = os.sched_getaffinity(0)
    cpus = rank_mask(spec, rank, world, original)
    os.sched_setaffinity(0, cpus)
    try:
        if os.sched_getaffinity(0) != cpus:
            raise RuntimeError("Unable to apply the requested dispatch CPU range")
        print(f"{label} rank {rank} CPUs {min(cpus)}-{max(cpus)}", flush=True)
        yield
    finally:
        os.sched_setaffinity(0, original)


@contextmanager
def dispatch_cpus(model):
    """Limit just the dispatch thread unless the early process option is on."""
    if not os.getenv("QWEN_DISPATCH_CPUS"):
        yield
        return
    with _rank_cpus(model.rank, model.tp, "Dispatch"):
        yield


@contextmanager
def worker_cpus():
    """New threads inherit this rank's mask before torch and HCCL initialize."""
    option = os.getenv("QWEN_PIN_WORKER", "0")
    if option == "0":
        yield
        return
    if option != "1" or not os.getenv("QWEN_DISPATCH_CPUS"):
        raise ValueError("QWEN_PIN_WORKER accepts 0 or 1 and needs QWEN_DISPATCH_CPUS when enabled")
    try:
        rank = int(os.environ["LOCAL_RANK"])
        world = int(os.environ["LOCAL_WORLD_SIZE"])
    except (ValueError, KeyError) as exc:
        raise ValueError("QWEN_PIN_WORKER requires LOCAL_RANK and LOCAL_WORLD_SIZE") from exc
    with _rank_cpus(rank, world, "Startup"):
        yield


def launch():
    # Keep CLI and package console entry points on the same import path.
    with worker_cpus():
        from .cli import main

        return main()

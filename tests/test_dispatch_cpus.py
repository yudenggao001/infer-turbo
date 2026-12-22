from types import SimpleNamespace

import pytest

from qwen_engine import startup


def test_mask_preserves_tp_order():
    spec = "9-12,1-4,28-31,5-8"
    assert startup.rank_mask(spec, 1, 4, set(range(5))) == {1, 2, 3, 4}
    assert startup.rank_mask(spec, 3, 4, set(range(20))) == {5, 6, 7, 8}


@pytest.mark.parametrize(
    "bad",
    ["0-1", "1,2", "0-1,2-1", "2-5,1-2", "2-4,0-6", "0-1,-1-2", "0-1,4-10", "1-2,3-9999999999"],
)
def test_invalid_specs(bad):
    with pytest.raises(ValueError, match="QWEN_DISPATCH_CPUS"):
        startup.rank_mask(bad, 1, 2, set(range(8)))


def test_mask_disabled(monkeypatch):
    monkeypatch.delenv("QWEN_DISPATCH_CPUS", raising=False)
    monkeypatch.delattr(startup.os, "sched_getaffinity", raising=False)
    with startup.dispatch_cpus(None):
        pass


@pytest.mark.parametrize("short_mask", [False, True])
def test_scope_and_restoration(monkeypatch, short_mask):
    allowed = set(range(8))
    updates = []

    def set_mask(tid, cpus):
        assert tid == 0
        updates.append(cpus)

    def get_mask(tid):
        assert tid == 0
        if not updates:
            return allowed
        return {3} if short_mask else updates[-1]

    monkeypatch.setattr(startup.os, "sched_setaffinity", set_mask, raising=False)
    monkeypatch.setattr(startup.os, "sched_getaffinity", get_mask, raising=False)
    monkeypatch.setenv("QWEN_DISPATCH_CPUS", "0-2,3-5")
    failure = pytest.raises(RuntimeError, match="Unable" if short_mask else "sentinel")
    with failure, startup.dispatch_cpus(SimpleNamespace(rank=1, tp=2)):
        assert not short_mask and updates == [{3, 4, 5}]
        raise RuntimeError("sentinel")
    assert updates == [{3, 4, 5}, allowed]

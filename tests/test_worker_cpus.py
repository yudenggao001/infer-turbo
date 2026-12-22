"""Validate early pinning without importing NPU libraries or changing affinity."""

import os
import sys
from types import SimpleNamespace

import pytest

from qwen_engine import startup


@pytest.fixture
def cpu(monkeypatch):
    seen = [set(range(12))]
    monkeypatch.setenv("QWEN_PIN_WORKER", "1")
    monkeypatch.setenv("QWEN_DISPATCH_CPUS", "0-4,6-10")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: seen[-1].copy(), raising=False)
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda pid, mask: seen.append(mask.copy()), raising=False
    )
    return seen


def test_worker_mask_survives_nested_dispatch(cpu):
    with pytest.raises(KeyboardInterrupt), startup.worker_cpus():
        assert cpu[-1] == set(range(6, 11))
        with startup.dispatch_cpus(SimpleNamespace(rank=1, tp=2)):
            assert cpu[-1] == set(range(6, 11))
        assert cpu[-1] == set(range(6, 11))
        raise KeyboardInterrupt
    assert cpu[-1] == set(range(12))


@pytest.mark.parametrize("option", [None, "0"])
def test_disabled(cpu, monkeypatch, option):
    if option is None:
        monkeypatch.delenv("QWEN_PIN_WORKER")
    else:
        monkeypatch.setenv("QWEN_PIN_WORKER", option)
    monkeypatch.delenv("LOCAL_RANK")
    with startup.worker_cpus():
        assert len(cpu) == 1
    assert len(cpu) == 1


@pytest.mark.parametrize(
    "key, value",
    [
        ("QWEN_PIN_WORKER", "True"),
        ("QWEN_DISPATCH_CPUS", ""),
        ("LOCAL_RANK", None),
        ("LOCAL_WORLD_SIZE", "bogus"),
        ("LOCAL_RANK", "2"),
        ("LOCAL_RANK", "-1"),
        ("LOCAL_WORLD_SIZE", "3"),
        ("QWEN_DISPATCH_CPUS", "1-4,3-7"),
        ("QWEN_DISPATCH_CPUS", "0-5,7-12"),
    ],
)
def test_invalid(cpu, monkeypatch, key, value):
    if value is None:
        monkeypatch.delenv(key)
    else:
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError), startup.worker_cpus():
        pytest.fail("Invalid worker CPU placement accepted")
    assert len(cpu) == 1


def test_launch_inside_context(cpu, monkeypatch):
    monkeypatch.setitem(sys.modules, "qwen_engine.cli", SimpleNamespace(main=lambda: cpu[-1]))
    assert startup.launch() == set(range(6, 11))
    assert cpu[-1] == set(range(12))

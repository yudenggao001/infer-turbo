import os
from types import SimpleNamespace

import pytest

from qwen_engine.cli import configure_collectives


@pytest.mark.parametrize(
    "device,world,mtp,expected",
    [("cpu", 4, 5, None), ("npu", 1, 5, None), ("npu", 4, 0, None), ("npu", 4, 5, "strict")],
)
def test_default_for_distributed_speculation(monkeypatch, device, world, mtp, expected):
    monkeypatch.delenv("HCCL_DETERMINISTIC", raising=False)
    monkeypatch.setenv("WORLD_SIZE", str(world))
    try:
        configure_collectives(SimpleNamespace(device=device, mtp=mtp))
        assert os.getenv("HCCL_DETERMINISTIC") == expected
    finally:
        os.environ.pop("HCCL_DETERMINISTIC", None)


def test_user_override_warns_once_on_leader(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("HCCL_DETERMINISTIC", "true")
    with pytest.warns(RuntimeWarning, match="verification width"):
        configure_collectives(SimpleNamespace(device="npu", mtp=5))
    assert os.getenv("HCCL_DETERMINISTIC") == "true"

"""A one-off scan after capture must not change process-wide collection settings."""

from unittest.mock import Mock, call

import pytest

from qwen_engine import startup


@pytest.mark.parametrize("n", [0, 987])
def test_collect(n, monkeypatch, capsys):
    fake = Mock()
    fake.get_freeze_count.return_value = n
    monkeypatch.setattr(startup, "gc", fake)
    startup.startup_collection("collect", 3)
    assert fake.mock_calls == [call.collect(2)]
    assert "rank=3 mode=collect elapsed_ms=" in capsys.readouterr().out


def test_default_and_unknown(monkeypatch):
    fake = Mock()
    monkeypatch.setattr(startup, "gc", fake)
    startup.startup_collection("off", 0)
    for value in ("freeze", "disable", "0"):
        with pytest.raises(ValueError, match="QWEN_GC_STARTUP"):
            startup.startup_collection(value, 0)
    assert not fake.mock_calls

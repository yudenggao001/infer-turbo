import os

import pytest

from qwen_engine.ascend import ROOT, worker_env


def test_worker_paths_are_child_only(monkeypatch, tmp_path):
    monkeypatch.setenv("QWEN_MTP_STEPS", "7")
    monkeypatch.setenv("PYTHONPATH", "/existing/site")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/existing/opp")
    previous = dict(os.environ)
    for name in ["overlay", "infer_ops/lib", "infer_ops/opp/vendors/infer_ops_math"]:
        (tmp_path / name).mkdir(parents=True)
    child = worker_env({"env": {"QWEN_DSPARK_FUSED": "1"}}, tmp_path)
    assert dict(os.environ) == previous
    assert child["PYTHONPATH"].split(os.pathsep) == [
        str(ROOT.parent),
        str(tmp_path / "overlay"),
        str(tmp_path),
        "/existing/site",
    ]
    assert "QWEN_MTP_STEPS" not in child and child["QWEN_DSPARK_FUSED"] == "1"
    assert child["LD_LIBRARY_PATH"].split(os.pathsep) == [
        str(tmp_path / "infer_ops/lib"),
        "/existing/lib",
    ]
    assert child["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep)[-1] == "/existing/opp"


def test_no_silent_fallback_to_system_ops(tmp_path):
    with pytest.raises(RuntimeError, match="Missing native runtime"):
        worker_env({"env": {}}, tmp_path)

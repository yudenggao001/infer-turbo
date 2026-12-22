"""Timing arithmetic on overlapping HCCL and ordinary device streams."""

import pytest

from tools.kernel_report import summarize


def test_union_uses_relative_microseconds(tmp_path):
    csv = tmp_path / "kernel_details.csv"
    csv.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"
        "hcom_allReduce__1,N/A,N/A,1798000000000000.025,3\n"
        "a,N/A,AI_CORE,1798000000000001.025,3\n"
        "b,N/A,AI_CORE,1798000000000001.750,1\n"
        "op,N/A,COMMUNICATION,1798000000000002.250,1\n"
        "c,N/A,AI_CORE,1798000000000004.150,1\n",
        encoding="utf8",
    )
    report = summarize(csv)
    assert report["total_ms"] == 0.009
    assert report["hccl_ms"] == 0.004
    assert report["timeline"] == {
        "gap_ms": 0.000125,
        "other_only_ms": 0.001775,
        "comm_only_ms": 0.001,
        "overlap_ms": 0.002225,
    }


@pytest.mark.parametrize("stamp", ["N/A", "nan", ""])
def test_missing_timestamp_preserves_totals(tmp_path, stamp):
    csv = tmp_path / "op_summary.csv"
    csv.write_text(
        "Op Name,Op Type,Task Type,Task Start Time(us),Task Duration(us)\n"
        f"a,matmul,AI_CORE,1,3\nb,matmul,AI_CORE,{stamp},2\n",
        encoding="utf8",
    )
    report = summarize(csv)
    assert report["timeline"] is None
    assert report["total_ms"] == 0.005

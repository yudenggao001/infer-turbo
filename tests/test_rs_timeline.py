"""Small exact traces, exercising both three-lane schedules without an NPU."""

import io
import tarfile
from dataclasses import replace

import pytest

from tools.rs_timeline import Span, partition, read, reconstruct, replay, schedule, summarize


def trace(order, ring, layers=4):
    main = reduced = gathered = 0
    side, ready, events = [0, 0], [0] * 3, []

    def add(t, d, name):
        events.append(Span(t, t + d, name))
        return t + d

    for i, (s, l) in enumerate(schedule(layers, order)):
        main = max(main, ready[l]) + 100
        if not s:
            main = add(main, 1000, "rmsnorm")
        if s % 2:
            main = add(main, 30000, "_z_gate16_mixed")
            main = add(main, 7000, "_z_mlp22_down" if ring else "xllmw8a8quantmatmul")
        elif s // 2 % 4 == 3:
            main = add(main, 10000, "xllmw8a8quantmatmul")
            main = add(main, 40000, "fusedinferattention")
            main = add(main, 7000, "xllmw8a8quantmatmul")
        else:
            main = add(main, 30000, "_z_qkv17_mixed")
            if not s:
                main = add(main, 500, "aclnnmatmul_matmulcommon_matmulv2")
            main = add(main, 8000, "aclnnmatmul_matmulv3common_matmulv3")
        begin = max(main, reduced, side[l % 2]) + 50
        reduced = add(begin, 530000 if i == 7 else 18000, "hcom_reducescatter")
        last = s + 1 == 2 * layers
        ab = bool(s % 2 and not last and (s // 2 + 1) % 4 != 3)
        local = reduced
        if not last:
            local = add(local, 4000, "xllmgammaaddrmsnormquant")
        if ab:
            add(local, 1000, "aclnnmatmul_matmulcommon_matmulv2")
        gathered = max(gathered, local)
        for k in range(1 if last else 2 + ab):
            gathered = add(gathered + 50, 22000 if k == 0 else 1000, "hcom_allgather")
        ready[l] = side[l % 2] = gathered
    # A later vocab-head AG is outside the target.
    add(gathered + 100, 1000, "hcom_allgather")
    return sorted(events, key=lambda x: x.start)


@pytest.mark.parametrize("order", ["wave", "stagger"])
@pytest.mark.parametrize("ring", [False, True])
def test_exact_schedule_and_counterfactual(order, ring):
    events = trace(order, ring)
    found, jobs = reconstruct(events, layers=4)
    assert found == order
    rows = partition(jobs)
    total = jobs[-1].ready - jobs[0].start
    assert replay(jobs) == total
    assert replay(jobs, independent=True) <= total
    assert replay(jobs, rs_cap=25000) < total
    for row in rows:
        assert row["gap_ns"] == row["blocked_ns"] + row["other_ns"]
        assert row["within_ag_calls_ns"] + row["between_ag_calls_ns"] == row["waiting_for_ag_ns"]
    stats, rows2 = summarize(events, layers=4, cap_us=25)
    assert rows == rows2
    assert stats["counts"]["stages"] == 24
    assert stats["counts"]["gamma"] == 21
    assert stats["counts"]["ab"] == 6
    assert stats["counts"]["ag"] == 51
    assert stats["counts"]["markers"].get("ring", 0) == 12 * int(ring)
    assert stats["sensitivity"]["rs_count_above_cap"] == 1
    assert stats["totals_ms"]["blocked"] > 0.4
    assert stats["totals_ms"]["other"] == 0.0023
    assert stats["largest_dependency_gaps"][0]["producer"] == 7


def test_reject_missing_tasks_or_invalid_edges():
    events = trace("stagger", True)
    with pytest.raises(ValueError, match="sequence"):
        summarize(events, order="wave", layers=4)
    broken = events.copy()
    i = next(i for i, e in enumerate(broken) if e.name.startswith("hcom_reducescatter"))
    broken[i] = replace(broken[i], start=0)
    with pytest.raises(ValueError, match="timing"):
        summarize(broken, layers=4)
    for name in (
        "hcom_reducescatter",
        "hcom_allgather",
        "xllmgammaaddrmsnormquant",
        "_z_gate16_mixed",
    ):
        with pytest.raises(ValueError):
            summarize([e for e in events if e.name != name], layers=4)


def test_read_csv_and_archive_without_losing_ns(tmp_path):
    path = tmp_path / "kernel_details.csv"
    data = (
        b"Name,Start Time(us),Duration(us)\n"
        b"hcom_reduceScatter,1798000000000000.025,1.002\n"
        b"hcom_allGather,1798000000000001.030,0.999\n"
    )
    path.write_bytes(data)
    events = read(path, "")
    assert events[1].start - events[0].end == 3
    archive = tmp_path / "test.tar.gz"
    with tarfile.open(archive, "w:gz") as f:
        for n in ("S2", "S5"):
            item = tarfile.TarInfo(f"{n}/kernel_details.csv")
            item.size = len(data)
            f.addfile(item, io.BytesIO(data))
    assert read(archive, "S5/") == events
    with pytest.raises(ValueError, match="one kernel"):
        read(archive, "")

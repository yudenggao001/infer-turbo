# SPDX-License-Identifier: Apache-2.0
"""CPU checks for row ownership, bank reuse and post-kernel tail coverage."""

import os
import runpy
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent
bench = SimpleNamespace(**runpy.run_path(str(ROOT / "bench.py")))
generate = SimpleNamespace(**runpy.run_path(str(ROOT / "generate.py")))


def plan(m):
    stripes = (m // 128 // 20) * 68
    rest = (m // 128 * 68 - stripes * 20) // 2
    ready = defaultdict(set)
    visits = Counter()
    paths = Counter()

    def quant(row, mode, owner):
        assert 0 <= row < m and row % 2 == 0
        key = row // 64
        assert len(ready[key]) == 34
        if owner is not None:
            assert all(w == owner for w, _ in ready[key])
            assert row < m // 2560 * 2560
        visits[row] += 1
        paths[mode] += 2

    for bid in range(20):
        begin = stripes * 20 + 2 * ((rest // 20) * bid + min(bid, rest % 20))
        count = stripes + 2 * (rest // 20 + (bid < rest % 20))
        for sub in range(2):
            owner = bid, sub
            for idx in range(1, count, 2):
                tile = (
                    ((idx // 68) * 20 + bid) * 68 + idx % 68
                    if idx < stripes
                    else begin + idx - stripes
                )
                top = (tile // 68) * 128 + 64 * sub
                assert tile % 2 == 1 and 0 <= top < m
                ready[top // 64].add((owner, tile % 68 // 2))
                if idx >= 68:
                    pair = idx % 68 // 2
                    if pair < 32:
                        old = (idx // 68 - 1) * 20 + bid
                        quant(old * 128 + 64 * sub + 2 * pair, "overlap", owner)
            last = (stripes // 68 - 1) * 20 + bid
            for pos in range(count - stripes, 64, 2):
                quant(last * 128 + 64 * sub + pos, "drain", owner)
    begin = m // 2560 * 2560
    groups = (m - begin) // 8
    for block in range(40):
        for idx in range(4 * (groups * block // 40), 4 * (groups * (block + 1) // 40)):
            quant(begin + idx * 2, "tail", None)
    assert len(ready) == m // 64
    assert all({col for _, col in cols} == set(range(34)) for cols in ready.values())
    assert visits == Counter(range(0, m, 2))
    return paths


@pytest.mark.parametrize("m", range(2560, 10241, 128))
def test_private_and_shared_rows(m):
    paths = plan(m)
    assert sum(paths.values()) == m
    assert paths["tail"] == m % 2560
    assert paths["drain"] <= 2560
    if m >= 5120:
        assert paths["overlap"] >= 2560


@pytest.fixture(scope="module")
def original():
    if not os.environ.get("INFER_OPS"):
        pytest.skip("Set INFER_OPS to infer-ops root or w8a8_kernel.h for source checks")
    return generate.read_source(Path(os.environ["INFER_OPS"]))


def test_recovery(original):
    lf = original.replace(b"\r\n", b"\n")
    files = generate.restore(lf)
    assert files == generate.restore(lf.replace(b"\n", b"\r\n"))
    assert {n: sha256(data).hexdigest() for n, data in files.items()} == generate.EXPECTED
    for name, data in files.items():
        assert data.endswith(b"\n")
        assert (b"\r" in data) == (name == "gate16_kernel.h")
    with TemporaryDirectory(dir=ROOT) as scratch:
        root = Path(scratch).resolve()
        generate.stage(files, root)
        generate.stage(files, root)
        folder = root / "build/source"
        assert {p.name: p.read_bytes() for p in folder.iterdir()} == files
        (folder / "gate34_kernel.h").write_bytes(b"unrelated\n")
        with pytest.raises(ValueError, match="Different"):
            generate.stage(files, root)
        assert (folder / "gate34_kernel.h").read_bytes() == b"unrelated\n"


def test_rejects_bad_input(original):
    lf = original.replace(b"\r\n", b"\n")
    for bad in (lf[:-1], lf + b"\r\n", lf + b"\rX\n", b" " + lf):
        with pytest.raises(ValueError):
            generate.restore(bad)


def test_sibling_source_endings(original, monkeypatch):
    files = generate.restore(original)
    with TemporaryDirectory(dir=ROOT) as scratch:
        for name in generate.SOURCES:
            path = Path(scratch) / name
            path.write_bytes(files[name].replace(b"\n", b"\r\n"))
            monkeypatch.setitem(generate.SOURCES, name, path)
        assert generate.restore(original) == files
        (Path(scratch) / "quant22.h").write_bytes(b"wrong\n")
        with pytest.raises(ValueError, match="quant22"):
            generate.restore(original)


def test_generation_preserves_cube_and_math(original):
    files = generate.restore(original)
    source = files["gate16_kernel.h"]
    output = generate.generate(source)
    old = source.decode().replace("\r\n", "\n")
    for start, end in (
        ("if ASC_IS_AIC", "if ASC_IS_AIV"),
        (
            "asc_bfloat162float(channel",
            "            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, e);",
        ),
    ):
        assert (
            old[old.index(start) : old.index(end)]
            == output[output.index(start) : output.index(end)]
        )
    with pytest.raises(ValueError):
        generate.generate(source[:-1])
    assert "uint32_t bank34 = 1U;" in output
    assert "uint32_t pass34 = 1U;" in output
    assert output.count("qwen_mlp22::Quant22(") == 2
    assert "((idx % 2) * qwen_mlp22::Bank22)" in output
    assert 8192 * 10 + (128 + 64 * 9) * 4 + 128 * 2 <= 96 * 1024
    assert 10 * (4352 * 2) + 4 * 2048 <= 96 * 1024
    assert (
        sha256(files["quant22.h"]).hexdigest()
        == "d1977699194b494721f1e248e4405c7a8663b55e6dd13021ab17c3872476fcd7"
    )


def test_tp_and_gate_padding():
    assert bench.sizes(4935) == (4936, 4992)
    assert bench.sizes(5120) == (5120, 5120)
    with pytest.raises(ValueError):
        bench.sizes(2432)
    with pytest.raises(ValueError):
        bench.sizes(10241)
    for real in (4992, 4935, 4993):
        n, m = bench.sizes(real)
        x, s = bench.inputs(real, 5, "cpu")
        assert x.shape == (m, 5120) and s.shape == (m,)
        assert torch.equal(x[real:n], x[real - 1 : real].expand(n - real, -1))
        assert not x[n:].count_nonzero()
        assert (s[n:] == 1.0).all()


def test_check_is_bitwise():
    a = torch.tensor([0.0], dtype=torch.float32)
    with pytest.raises(AssertionError, match="mismatch"):
        bench.check("signed-zero", a, -a)

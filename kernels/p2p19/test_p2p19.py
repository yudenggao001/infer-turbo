# SPDX-License-Identifier: Apache-2.0
"""Host checks, without importing CANN or running a device kernel."""

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import bench
import generate_kernel
import p2p19
import pytest
import torch


def normalize(x, r, gamma):
    # Mirror the arithmetic order, not the internal vector reduction layout.
    v = x[0].float()
    for peer in x[1:]:
        v = v + peer.float()
    v = v + r.float()
    return (
        v * (1 / (v.square().mean(-1, True) + 1e-6).sqrt()) * gamma.float()
    ).bfloat16(), v.bfloat16()


@pytest.mark.parametrize("rows", [4, 32, 64, 96, 128, 160])
def test_residual_chain(rows):
    rng = torch.Generator().manual_seed(268)
    r = torch.randn(rows, 5120, generator=rng).bfloat16()
    rs = list(r.chunk(4))
    gamma = torch.randn(5120, generator=rng).bfloat16()
    for _ in range(4):
        x = torch.randn(4, rows, 5120, generator=rng).bfloat16()
        h, r = normalize(x, r, gamma)
        state = [normalize(a, b, gamma) for a, b in zip(x.chunk(4, dim=1), rs, strict=True)]
        hs, rs = zip(*state, strict=True)
        assert not bench.mismatch(h, torch.cat(hs))
        assert not bench.mismatch(r, torch.cat(rs))


def test_tp4_peer_slots_and_ring():
    for rank in range(4):
        peers = [r for r in range(4) if r != rank]
        for p, remote in enumerate(peers):
            assert remote == p + (p >= rank)
            assert rank - (p < rank) == [r for r in range(4) if r != remote].index(rank)
    gen = [0] * 48
    for n in [128, 32, 64, 96, 160, 4] * 8:
        for mode in ["base", "direct", "shard"]:
            before = sum(gen)
            grid = n // 4 if mode == "shard" else min(n, 40)
            for cid in range(grid):
                increments = 2 if mode == "shard" else n // grid + (cid < n % grid)
                slots = [(gen[cid] + t + 1) % 8 for t in range(increments)]
                assert len(set(slots)) == increments <= 4
                for slot in slots:
                    assert ((slot * 48 + cid + 1) * 5120 * 2) <= 8 * 48 * 5120 * 2
                gen[cid] += increments
            assert sum(gen) - before == bench.advances(mode, n, 1)
    assert max(gen) > 8 and p2p19.PEER_BYTES == 3956736


def test_bad_args_and_zero_sign():
    with pytest.raises(SystemExit):
        bench.parse(["--rows", "31"])
    assert bench.mismatch(torch.tensor([-0.0]), torch.tensor([0.0])) == 1


def test_peer_resolver():
    class Mapping:
        def __call__(self, address, other):
            return address + (other + 1) * (1 << 26)

    ipc = torch.empty(3 * p2p19.PEER_BYTES, dtype=torch.uint8)
    api = SimpleNamespace(
        aclshmem_my_pe=lambda: 1, aclshmem_n_pes=lambda: 4, aclshmem_ptr=Mapping()
    )
    rings = SimpleNamespace(ipc=ipc, handles=[api])
    assert p2p19.resolve(rings, 1) == tuple(ipc.data_ptr() + n * (1 << 26) for n in (1, 3, 4))
    with pytest.raises(RuntimeError, match="rank mismatch"):
        p2p19.resolve(rings, 2)


def test_generator():
    if "INFER_OPS" not in os.environ:
        pytest.skip("Set INFER_OPS to test the local source")
    header = generate_kernel.generate(Path(os.environ["INFER_OPS"]))
    assert hashlib.sha256(header).hexdigest() == generate_kernel.TARGET
    shard = header.split(b"class Shard")[1]
    assert b"resGm[localOff]" in shard and b"resOutGm[localOff]" in shard
    assert b"resGm[myRowOff]" not in shard and b"resOutGm[myRowOff]" not in shard
    assert b"Quantize" not in shard and b"gen2" not in shard
    assert shard.count(b"tileSignal_.Publish(") == 2
    assert b"yGm[peerRowOff]" in shard and b"yGm[myRowOff]" in shard
    assert shard.count(b"{") == shard.count(b"}") - 1

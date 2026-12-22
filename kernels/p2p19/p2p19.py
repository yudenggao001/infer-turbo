# SPDX-License-Identifier: Apache-2.0
"""TP4 shard reducer using the live DecodeRings object's symmetric allocation."""

import ctypes
from functools import cache
from pathlib import Path

import torch
import torch.distributed as dist

H = 5120
MAX_CORES = 48
PEER_BYTES = 8 * MAX_CORES * (H * 2 + 8 * 8)


@cache
def load():
    libs = list(Path(__file__).resolve().parent.glob("_p2p19_op*.so"))
    if len(libs) != 1:
        raise RuntimeError("Expected one _p2p19_op*.so, run bash build.sh first")
    torch.ops.load_library(str(libs[0]))
    return torch.ops.qwen_p2p19.run.default


def resolve(rings, rank):
    # Bind to the existing runtime handle, never a second SHMEM instance.
    lib = rings.handles[-1]
    if lib.aclshmem_my_pe() != rank or lib.aclshmem_n_pes() != 4:
        raise RuntimeError("ACLSHMEM TP4 rank mismatch")
    ipc = rings.ipc
    if ipc.dtype != torch.uint8 or ipc.numel() != PEER_BYTES * 3 or not ipc.is_contiguous():
        raise ValueError("Unexpected symmetric allocation")
    ptr = lib.aclshmem_ptr
    ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
    ptr.restype = ctypes.c_void_p
    peers = []
    for other in range(4):
        if other == rank:
            continue
        addr = ptr(ipc.data_ptr(), other)
        if not addr or addr % 32 or addr == ipc.data_ptr():
            raise RuntimeError("No direct ACLSHMEM mapping for this TP4 group")
        last = ipc.numel() - 32
        if ptr(ipc.data_ptr() + last, other) != addr + last:
            raise RuntimeError("Invalid range of symmetric peer mapping")
        peers.append(addr)
    if len(set(peers)) != 3:
        raise RuntimeError("Peer mapping collision")
    return tuple(peers)


class Bound:
    """Keep one rank-local residual across a chain of same-row projections."""

    def __init__(self, rings):
        self.rank = dist.get_rank()
        self.rings = rings
        self.op = load()
        if dist.get_world_size() != 4 or torch.npu.current_device() != rings.ipc.device.index:
            raise RuntimeError("Expected local TP4 on the current NPU")
        self.peers = resolve(rings, self.rank)
        self.address = rings.ipc.data_ptr()

    def call(self, x, residual, gamma, eps, *, shard=True):
        rings = self.rings
        if rings.ops is None or rings.ipc.data_ptr() != self.address:
            raise RuntimeError("Closed or changed P2P ring")
        return self.op(x, residual, gamma, rings.ipc, rings.gen, self.rank, *self.peers, eps, shard)

    def local(self, residual):
        if residual.ndim != 2 or residual.size(1) != H or residual.size(0) % 4:
            raise ValueError("Expected a full [T,5120] residual with T divisible by four")
        return residual.chunk(4)[self.rank]

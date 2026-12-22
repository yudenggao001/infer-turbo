"""One-node TP4 BF16 AllReduce, residual addition and RMSNorm for Qwen decode."""

import atexit
import ctypes
import os
from functools import cache

import torch
import torch.distributed as dist

# infer_ops XllmP2pAllreduceAddRmsNorm, H=5120. Each of eight ring slots
# has one BF16 row and eight int64 flag words for each of up to 48 AIVs.
_PEER_BYTES = 8 * 48 * (5120 * 2 + 8 * 8)
_MAX_TOKENS = 160


def _load():
    import infer_ops
    from infer_ops.ops import comm_norm

    # Resolve ACLSHMEM against the bundled runtime before _fused_ext loads.
    # MemFabric exports a duplicate device identifier with different state.
    handles = []
    for lib in ("libshmem_utils.so", "libshmem.so"):
        mode = ctypes.RTLD_LOCAL
        if lib == "libshmem.so":
            mode |= getattr(os, "RTLD_DEEPBIND", 0)
        handles.append(ctypes.CDLL(str(infer_ops.get_shmem_lib_dir() / lib), mode=mode))
    comm_norm.initialize_fused()
    if not comm_norm.has_shmem() or not comm_norm.provider_info().get("ar_rms"):
        raise RuntimeError("QWEN_P2P_DECODE requires ACLSHMEM and XllmP2pAllreduceAddRmsNorm")
    return comm_norm, handles


def _uid(ops, rank, device):
    # Use the existing HCCL group. All ranks use exactly the same ID size.
    data = ops.get_shmem_unique_id() if rank == 0 else b""
    size = torch.tensor([len(data)], device=device, dtype=torch.int32)
    dist.broadcast(size, 0)
    buf = torch.empty(int(size.item()), device=device, dtype=torch.int32)
    if rank == 0:
        buf.copy_(torch.tensor(list(data), dtype=torch.int32))
    dist.broadcast(buf, 0)
    return bytes(buf.tolist())


class DecodeRings:
    """Keep the exact same ipc and generation addresses for all ACL graphs."""

    def __init__(self, ops, handles, rank, device):
        self.ops, self.handles = ops, handles
        ops.ensure_acl_device(device.index)
        uid = _uid(ops, rank, device)
        ops.init_shmem(rank, 4, 32 << 20, uid)
        try:
            self.ipc = ops.alloc_shmem_uint8(3 * _PEER_BYTES, device.index)
            self.gen = torch.zeros(48 * 8, dtype=torch.int64, device=device)
            ops.shmem_barrier_all()
        except BaseException:
            ops.finalize_shmem()
            raise

    def close(self):
        if self.ops is not None:
            try:
                torch.npu.synchronize()
            finally:
                self.ops.finalize_shmem()
                self.ops = None

    def reduce(self, delta, residual, norm):
        # RMS stores (1 + checkpoint_weight), so gamma_offset must be zero.
        y, r = self.ops.p2p_ar_rmsnorm(
            delta.flatten(0, 1),
            residual.flatten(0, 1),
            norm.weight,
            self.ipc,
            self.gen,
            norm.eps,
            0.0,
        )
        return y.view_as(delta), r.view_as(delta)

    def check(self, rank, norm):
        """Reject rank- or verification-width-dependent results before capture."""
        # 1 + sum(1, 2, 3, 4) = 11. This also catches missing peers,
        # a disabled SHMEM kernel and accidental double application of gamma+1.
        unit = norm.weight.new_ones((1, 1, 5120))
        y, r = self.reduce(unit * (rank + 1), unit, norm)
        invalid = (r != 11).any() | ((y - norm.weight).abs() > 0.01 * norm.weight.abs()).any()
        rng = torch.Generator().manual_seed(230 + rank)
        rows = torch.randn(8, 6, 5120, generator=rng).to(norm.weight)
        residual = torch.ones_like(rows)
        together = self.reduce(rows, residual, norm)
        by_position = [
            self.reduce(rows[:, i : i + 1].contiguous(), residual[:, :1].contiguous(), norm)
            for i in range(6)
        ]
        mismatch = invalid.int().reshape(1)
        for i, value in enumerate(together):
            ref = torch.cat([p[i] for p in by_position], dim=1)
            leader = value.clone()
            dist.broadcast(leader, 0)
            mismatch += (value != ref).any().int()
            mismatch += (value != leader).any().int()
        dist.all_reduce(mismatch)
        if mismatch.item():
            raise RuntimeError(
                "P2P residual or norm failed the value, TP rank or verification width check"
            )

    def forward(self, model, x, batch):
        # Carry the BF16 residual across layers. Each MLP reduction produces
        # the normalized input of the next attention, or the final RMS output.
        layers = model.layers
        h = layers[0].pre(x)
        for i, layer in enumerate(layers):
            h, x = self.reduce(layer.attn(h, batch), x, layer.post)
            norm = layers[i + 1].pre if i + 1 < len(layers) else model.norm
            h, x = self.reduce(layer.mlp(h), x, norm)
        return h


@cache
def _rings(rank, device):
    rings = DecodeRings(*_load(), rank, device)
    atexit.register(rings.close)
    return rings


def prepare(model):
    c = model.cfg
    if (
        model.device.type != "npu"
        or model.tp != 4
        or int(os.getenv("LOCAL_WORLD_SIZE", "0")) != 4
        or c.q4
        or c.num_experts
        or c.hidden_size != 5120
        or model.embed.dtype != torch.bfloat16
        or model.layout.slots * (model.draft + 1) > _MAX_TOKENS
    ):
        raise ValueError(
            "QWEN_P2P_DECODE requires local TP4, dense BF16 Qwen3.x "
            "on NPU, hidden size 5120 and slots * (draft + 1) <= 160"
        )
    rings = _rings(model.rank, model.device)
    rings.check(model.rank, model.norm)
    return rings

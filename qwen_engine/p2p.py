"""One-node TP4 BF16 AllReduce, residual addition and RMSNorm for Qwen decode."""

import atexit
import ctypes
import os
from functools import cache

import torch
import torch.distributed as dist

from .attention import Delta
from .linear import swiglu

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

    def reduce_quant(self, delta, residual, norm, *, dual=False):
        # All collectives share the same generation counters and BF16 ring.
        # DeltaNet also needs the BF16 normalized activation for its A/B GEMM.
        op = self.ops.p2p_ar_rmsnorm_quant_dual if dual else self.ops.p2p_ar_rmsnorm_quant
        outputs = op(
            delta.flatten(0, 1),
            residual.flatten(0, 1),
            norm.weight,
            self.ipc,
            self.gen,
            norm.eps,
            0.0,
        )
        q, step, r = outputs[:3]
        if dual:
            return q, step, r.view_as(delta), outputs[3].view_as(delta)
        return q, step, r.view_as(delta)

    @staticmethod
    def _compare(mismatch, together, by_position):
        for i, value in enumerate(together):
            ref = torch.cat([p[i] for p in by_position], dim=1)
            leader = value.clone()
            dist.broadcast(leader, 0)
            mismatch += (value != ref).any().int()
            mismatch += (value != leader).any().int()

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
        self._compare(mismatch, together, by_position)
        dist.all_reduce(mismatch)
        if mismatch.item():
            raise RuntimeError(
                "P2P residual or norm failed the value, TP rank or verification width check"
            )

    def check_quant(self, rank, norm, slots, width, *, dual=False):
        """Exercise direct and reduce-scatter tilings before graph capture."""
        unit = norm.weight.new_ones((1, 1, 5120))
        q, step, r, *hidden = self.reduce_quant(unit * (rank + 1), unit, norm, dual=dual)
        if q.dtype != torch.int8 or step.dtype != torch.float32 or r.dtype != torch.bfloat16:
            raise RuntimeError("Invalid QWEN_P2P_QUANT output dtypes")
        # The normalized sum of four constant ranks plus the residual is ~1.
        gamma = norm.weight.float()
        error = (q.float() * step[:, None] - gamma).abs()
        invalid = (r != 11).any() | (~torch.isfinite(step)).any() | (step <= 0).any()
        invalid |= (error > step[:, None] + gamma.abs() * 0.01).any()
        if dual:
            h = hidden[0]
            if h.dtype != torch.bfloat16:
                raise RuntimeError("Invalid QWEN_P2P_QUANT=dual normalized output dtype")
            invalid |= (~torch.isfinite(h)).any() | ((h - gamma).abs() > 0.01 * gamma.abs()).any()
        mismatch = invalid.int().reshape(1)
        rng = torch.Generator().manual_seed(493 + rank)
        rows = torch.randn(slots, width, 5120, generator=rng).to(norm.weight)

        def run(x):
            q, step, r, *hidden = self.reduce_quant(x, torch.ones_like(x), norm, dual=dual)
            return q.view_as(x), step.view(x.shape[:2]), r, *hidden

        # TP4 can switch kernels at T >= 24 and T divisible by four. Check
        # each reachable decode batch, including partial batches in the tail.
        for size in range(1, slots + 1):
            packet = rows[:size]
            together = run(packet)
            columns = [run(col.contiguous()) for col in packet.split(1, dim=1)]
            self._compare(mismatch, together, columns)
        dist.all_reduce(mismatch)
        if mismatch.item():
            raise RuntimeError(
                "P2P codes, scales, residual or norm failed the value, TP rank "
                "or verification width check"
            )

    def predict(self, model, x, batch, last):
        """Refresh all MTP keys and values but run the FFN only at the accepted end."""
        layer = model.predictor
        delta = layer.attn(layer.pre(x), batch)
        h, residual = self.reduce(delta, x, layer.post)
        if x.size(1) > 1:
            index = last[:, None, None].expand(-1, 1, x.size(-1))
            h = h.gather(1, index)
            residual = residual.gather(1, index)
        y, _ = self.reduce(layer.mlp(h), residual, model.mtp_norm)
        return y

    @staticmethod
    def fits_prompt(batch):
        # The ring is indexed by the total number of tokens. Ragged prompts
        # are already flattened. Do not switch reducers inside longer requests.
        return (
            batch.prefill
            and batch.accepted is None
            and not any(batch.starts)
            and batch.ids.numel() <= _MAX_TOKENS
        )

    def check_shards(self, ring, norm, sizes, packet=None, packed_rows=()):
        """Exercise both collectives on the same ring before capturing a graph."""
        mismatch = norm.weight.new_zeros((1,), dtype=torch.int32)
        common = torch.Generator().manual_seed(154)
        independent = torch.Generator().manual_seed(821 + ring.rank)
        for n in sorted(sizes):
            res = torch.randn(n, 5120, generator=common).to(norm.weight)
            x = torch.randn(n, 5120, generator=independent).to(norm.weight)
            local = ring.local(res)
            for _ in range(2):
                expected, full = self.reduce(x[None], res[None], norm)
                if n in packed_rows:
                    import torch_npu

                    q, step, local, h = packet.call(x, local, norm.weight, norm.eps, audit=True)
                    codes, factor = torch_npu.npu_dynamic_quant(expected[0], dst_type=torch.int8)
                    mismatch += (q != codes).any().int()
                    mismatch += (
                        (step.flatten().view(torch.int32) != factor.flatten().view(torch.int32))
                        .any()
                        .int()
                    )
                    mismatch += (ring.local(expected[0]) != h).any().int()
                else:
                    h, local = ring.call(x, local, norm.weight, norm.eps)
                    mismatch += (expected[0] != h).any().int()
                res = full[0]
                mismatch += (ring.local(res) != local).any().int()
        dist.all_reduce(mismatch)
        if mismatch.item():
            raise RuntimeError("TP4 residual shard or normalized output disagrees with full P2P")

    @staticmethod
    def sharded(model, x, batch):
        """Keep only the owned residual, while all projections still see every row."""
        ring = model.residual_ring
        residual = ring.local(x.flatten(0, 1))

        def reduce(delta, norm, local):
            h, state = ring.call(delta.flatten(0, 1), local, norm.weight, norm.eps)
            return h.view_as(delta), state

        n = x.size(0) * x.size(1)
        packed = n in getattr(model, "packed_residual_rows", ())
        delta = None
        spark = getattr(model, "dspark", None)
        taps = []
        for i, layer in enumerate(model.layers):
            attn = layer.attn
            if packed and delta is not None and not isinstance(attn, Delta):
                q, step, residual = model.packed_residual_ring.call(
                    delta.flatten(0, 1), residual, layer.pre.weight, layer.pre.eps
                )
                qkv = attn.qkv.from_quant(q, step, x.dtype).view(*x.shape[:2], -1)
                delta = attn.projected(qkv, batch)
            else:
                if delta is None:
                    h = layer.pre(x)
                else:
                    h, residual = reduce(delta, layer.pre, residual)
                delta = attn(h, batch)
            if spark is not None and i - 1 in spark.taps:
                taps.append(residual)

            if packed:
                q, step, residual = model.packed_residual_ring.call(
                    delta.flatten(0, 1), residual, layer.post.weight, layer.post.eps
                )
                gate = layer.mlp.gate_up
                if layer.mlp.decode_gate is not None and n <= 32:
                    y = layer.mlp.decode_gate(q, gate.weight, gate.scale, step.reshape(-1), 0, 17)
                else:
                    y = swiglu(gate.from_quant(q, step, x.dtype))
                delta = layer.mlp.out(y.view(*x.shape[:2], -1))
            else:
                h, residual = reduce(delta, layer.post, residual)
                delta = layer.mlp(h)
        result, residual = reduce(delta, model.norm, residual)
        if spark is not None:
            if len(model.layers) - 1 in spark.taps:
                taps.append(residual)
            # Each rank owns contiguous, complete hidden rows. Project the
            # concatenated taps locally and gather only one hidden per row.
            local = spark.project(taps)
            batch.ds_context = local.new_empty(n, local.size(-1))
            dist.all_gather_into_tensor(batch.ds_context, local)
        return result

    def forward(self, model, x, batch):
        if (
            getattr(model, "residual_ring", None) is not None
            and not batch.prefill
            and x.size(0) * x.size(1) in model.residual_rows
        ):
            return self.sharded(model, x, batch)
        # Carry the BF16 residual across layers. Each MLP reduction produces
        # the normalized input of the next attention, or the final RMS output.
        layers = model.layers
        quant = getattr(model, "p2p_quant", False)
        mode = getattr(model, "p2p_attn", "0")
        for i, layer in enumerate(layers):
            attn = layer.attn
            if not i:
                delta = attn(layer.pre(x), batch)
            elif mode == "dual" and isinstance(attn, Delta):
                q, step, x, h = self.reduce_quant(delta, x, layer.pre, dual=True)
                qkvz = attn.proj.from_quant(q, step, x.dtype).view(*x.shape[:2], -1)
                delta = attn(h, batch, qkvz=qkvz)
            elif mode in ("attn", "dual") and not isinstance(attn, Delta):
                q, step, x = self.reduce_quant(delta, x, layer.pre)
                qkv = attn.qkv.from_quant(q, step, x.dtype).view(*x.shape[:2], -1)
                delta = attn.projected(qkv, batch)
            else:
                h, x = self.reduce(delta, x, layer.pre)
                delta = attn(h, batch)
            # The pre-attention reduction above formed the previous layer's residual.
            spark = getattr(model, "dspark", None)
            if spark is not None and i - 1 in spark.taps:
                batch.taps.append(x)
            if quant:
                q, step, x = self.reduce_quant(delta, x, layer.post)
                gate_up = layer.mlp.gate_up.from_quant(q, step, x.dtype)
                delta = layer.mlp.out(swiglu(gate_up)).view_as(x)
            else:
                h, x = self.reduce(delta, x, layer.post)
                delta = layer.mlp(h)
        result, residual = self.reduce(delta, x, model.norm)
        if spark is not None and len(layers) - 1 in spark.taps:
            batch.taps.append(residual)
        return result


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
        or (
            model.layout.slots * (model.draft + 1) > _MAX_TOKENS
            and (model.draft != 31 or model.layout.slots * (model.proposal_steps + 1) > _MAX_TOKENS)
        )
    ):
        raise ValueError(
            "QWEN_P2P_DECODE requires local TP4, dense BF16 Qwen3.x "
            "on NPU, hidden size 5120 and slots * (draft + 1) <= 160"
        )
    mode = os.getenv("QWEN_P2P_QUANT", "0")
    if model.draft == 31 and mode != "0":
        raise ValueError("Two verification windows currently support unquantized P2P reductions")
    if mode not in ("0", "1", "attn", "dual"):
        raise ValueError("QWEN_P2P_QUANT must be 0, 1, attn or dual")
    quant = mode != "0"
    if quant and any(
        layer.mlp.gate_up.scale is None
        or not callable(getattr(layer.mlp.gate_up, "from_quant", None))
        for layer in model.layers
    ):
        raise ValueError("QWEN_P2P_QUANT requires W8A8 gate/up projections with from_quant")
    dual_norm = None
    if mode in ("attn", "dual"):
        for layer in model.layers[1:]:
            attn = layer.attn
            if isinstance(attn, Delta):
                if mode != "dual":
                    continue
                if attn.full is not None:
                    raise ValueError("QWEN_P2P_QUANT=dual conflicts with QWEN_GDN_FULL")
                if attn.ab.weight.dtype != torch.bfloat16:
                    raise ValueError("QWEN_P2P_QUANT=dual needs BF16 GDN A/B projections")
                proj = attn.proj
                if dual_norm is None:
                    dual_norm = layer.pre
            else:
                proj = attn.qkv
            if proj.scale is None or not callable(getattr(proj, "from_quant", None)):
                raise ValueError("Attention P2P quantization requires W8A8 QKV/Z with from_quant")
        if mode == "dual" and dual_norm is None:
            raise ValueError("QWEN_P2P_QUANT=dual needs a GDN layer after the first layer")
    rings = _rings(model.rank, model.device)
    if quant and not rings.ops.provider_info().get("ar_rms_quant"):
        raise RuntimeError("QWEN_P2P_QUANT requires XllmP2pAllreduceAddRmsNormQuant")
    if dual_norm is not None and not callable(
        getattr(rings.ops, "p2p_ar_rmsnorm_quant_dual", None)
    ):
        raise RuntimeError("QWEN_P2P_QUANT=dual requires infer_ops.p2p_ar_rmsnorm_quant_dual")
    rings.check(model.rank, model.norm)
    if quant:
        rings.check_quant(model.rank, model.layers[0].post, model.layout.slots, model.draft + 1)
    if dual_norm is not None:
        rings.check_quant(model.rank, dual_norm, model.layout.slots, model.draft + 1, dual=True)
    # The SHMEM allocation is shared across models. Keep feature selection local.
    model.p2p_quant = quant
    model.p2p_attn = mode
    sizes = os.getenv("QWEN_RESIDUAL_ROWS", "0")
    packed = os.getenv("QWEN_PACKED_RESIDUAL_ROWS", "0")
    if sizes == "0" and packed != "0":
        raise ValueError("QWEN_PACKED_RESIDUAL_ROWS needs QWEN_RESIDUAL_ROWS")
    if sizes != "0":
        selected = frozenset(int(key) for key in sizes.split(","))
        if any(n < 4 or n > 128 or n % 4 for n in selected) or quant:
            raise ValueError(
                "QWEN_RESIDUAL_ROWS needs multiples of four in 4..128 and ordinary BF16 rings"
            )
        from p2p19 import Bound

        model.residual_rows = selected
        model.residual_ring = Bound(rings)
        packet, packed_rows = None, frozenset()
        if packed != "0":
            packed_rows = frozenset(int(key) for key in packed.split(","))
            if min(packed_rows) < 8 or not packed_rows <= selected:
                raise ValueError("Packed residual rows must be selected shards of at least 8 rows")
            if any(
                layer.mlp.gate_up.scale is None
                or (not isinstance(layer.attn, Delta) and layer.attn.qkv.scale is None)
                for layer in model.layers
            ):
                raise ValueError("Packed residuals need W8A8 feed-forward and attention inputs")
            import p2p20

            packet = p2p20.Bound(model.residual_ring, os.getenv("QWEN_P2P20_MODE"))
            model.packed_residual_rows, model.packed_residual_ring = packed_rows, packet
        rings.check_shards(model.residual_ring, model.norm, selected, packet, packed_rows)
    return rings

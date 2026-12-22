"""Single text position axis, per-request KV block tables and hybrid recurrent state."""

import math
import os
from itertools import accumulate

import torch
import torch.nn.functional as F

from .gdn import gdn
from .gdn_full import prepare_full


class RMS:
    def __init__(self, w, name):
        self.eps = w.cfg.rms_norm_eps
        self.weight = (1 + w.tensor(name + ".weight", torch.float32)).to(w.dtype)

    def __call__(self, x):
        if x.device.type == "npu":
            import torch_npu

            return torch_npu.npu_rms_norm(x.contiguous(), self.weight, epsilon=self.eps)[0]
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


class Layout:
    block = 128
    capture = None

    def __init__(self, w, slots, max_length, draft, backend, ssm_dtype, kv_tokens):
        c = w.cfg
        self.q4 = c.q4
        self.slots, self.draft, self.backend, self.ssm_dtype = slots, draft, backend, ssm_dtype
        self.overlap_tile = os.getenv("QWEN_OVERLAP_TILE") == "1"
        self.gdn_group_tokens = int(os.getenv("QWEN_GDN_GROUP_TOKENS", "8192"))
        if self.gdn_group_tokens < 1:
            raise ValueError("QWEN_GDN_GROUP_TOKENS must be positive")
        self.gdn_fresh = os.getenv("QWEN_GDN_FRESH") == "1"
        if self.gdn_fresh and backend != "infer_ops":
            raise ValueError("QWEN_GDN_FRESH needs --gdn infer_ops")
        self.device = w.device
        self.capacity = math.ceil((max_length + draft * 2) / self.block) * self.block
        self.pooled = kv_tokens is not None
        self.num_blocks = slots * self.capacity // self.block
        if self.pooled:
            if c.q4 or kv_tokens // self.block < max(slots, self.capacity // self.block):
                raise ValueError(
                    "KV pool requires Qwen3.x and room for a full request plus draft padding"
                )
            self.num_blocks = min(self.num_blocks, kv_tokens // self.block)
        self.steps = torch.arange(self.capacity, device=w.device)
        freq = c.theta ** (
            -torch.arange(0, c.rotary_dim, 2, device=w.device, dtype=torch.float32) / c.rotary_dim
        )
        angles = (self.steps.float()[:, None] * freq).repeat(1, 2)
        self.cos, self.sin = angles.cos().to(w.dtype), angles.sin().to(w.dtype)
        self.mask = None
        if w.device.type == "npu":
            self.mask = torch.ones(2048, 2048, dtype=torch.bool, device=w.device).triu_(1)
        self.blocks = torch.arange(
            slots * self.capacity // self.block, device=w.device, dtype=torch.int32
        ).view(slots, -1)
        if self.pooled:
            # Distinct dummy rows for graph warmup. No real request is admitted yet.
            self.blocks.zero_()
            self.blocks[:, 0] = torch.arange(slots, device=w.device, dtype=torch.int32)
        self.pages = torch.arange(slots * (1 + draft), device=w.device, dtype=torch.int32).view(
            slots, -1
        )

    def physical(self, table, pos):
        pages = table.gather(1, pos // self.block)
        return (pages.long() * self.block + pos % self.block).flatten()


class Batch:
    """Build indices once per launch and share them across all layers."""

    def __init__(
        self,
        layout,
        ids,
        rows,
        starts,
        accepted=None,
        *,
        prefill=False,
        lengths=None,
        metadata=None,
    ):
        self.prefill = prefill
        self.ids, self.rows, self.starts = ids, rows, starts
        self.sizes = None if lengths is None else list(lengths)
        if self.sizes is None:
            length = ids.size(1)
            self.lengths = [s + length for s in starts]
            self.cumulative = list(range(length, length * (len(rows) + 1), length))
            data = metadata
            if data is None:
                data = torch.tensor([rows, starts], device=layout.device, dtype=torch.long)
            self.slots = data[0]
            pos = data[1, :, None] + layout.steps[:length]
            self.block_table = layout.blocks.index_select(0, self.slots)
            self.offsets = (
                layout.physical(self.block_table, pos)
                if layout.pooled
                else (self.slots[:, None] * layout.capacity + pos).flatten()
            )
        else:
            pos = self._packed(layout, accepted)
        self.positions = pos
        self.cos = layout.cos.index_select(0, pos.flatten()).view(*ids.shape, 1, -1)
        self.sin = layout.sin.index_select(0, pos.flatten()).view(*ids.shape, 1, -1)
        pages = layout.pages.index_select(0, self.slots)
        self.pages = pages if accepted is not None else pages[:, 0].contiguous()
        self.accepted = accepted
        self.verify_pair = None
        if accepted is not None and layout.draft == 31:
            # Roll the two checkpoint banks together, keeping the convolution
            # slot and SSM page for the prior accepted token in the same bank.
            second = accepted > 16
            alt = torch.cat((pages[:, 16:], pages[:, :16]), -1)
            physical = torch.where(second[:, None], alt, pages)
            self.pages = physical[:, :16].contiguous()
            self.accepted = torch.where(second, accepted - 16, accepted)
            if length > 16:
                # Column 16 reads the first packet's final SSM checkpoint.
                # The sixteen writes use only the other bank.
                nxt = torch.cat((physical[:, 16:], physical[:, 15:16]), -1)
                self.verify_pair = (
                    nxt,
                    torch.full_like(accepted, 17),
                    nxt[:, 0].long().contiguous(),
                )
        self.fresh = [s * (1 + layout.draft) for s, start in zip(rows, starts) if start == 0]
        if self.fresh:
            self.fresh = torch.tensor(self.fresh, device=layout.device, dtype=torch.long)
        else:
            self.fresh = None
        self.gdn_reads = None
        if (
            self.fresh is not None
            and prefill
            and accepted is None
            and ids.size(1) > 1
            and layout.gdn_fresh
        ):
            # Negative read means no initial conv or SSM state. Writes always
            # target the real pages, including physical page zero.
            self.gdn_reads = torch.tensor(
                [-1 if pos == 0 else row * (1 + layout.draft) for row, pos in zip(rows, starts)],
                dtype=torch.int32,
                device=layout.device,
            )

    def _packed(self, layout, accepted):
        rows, starts, sizes = self.rows, self.starts, self.sizes
        if (
            not self.prefill
            or layout.q4
            or accepted is not None
            or not sizes
            or len(rows) != len(sizes)
            or len(starts) != len(rows)
            or len(set(rows)) != len(rows)
            or min(rows) < 0
            or max(rows) >= layout.slots
            or min(sizes) < 1
            or min(starts) < 0
            or self.ids.shape != (1, sum(sizes))
        ):
            raise ValueError("Packed prefill requires distinct Qwen3.x rows and [1,sum(lengths)]")
        self.lengths = [s + n for s, n in zip(starts, sizes)]
        if max(self.lengths) > layout.capacity:
            raise ValueError("Packed prefill exceeds KV capacity")
        # FIA uses cumulative query ends but per-request KV lengths for paged KV.
        self.cumulative = list(accumulate(sizes))
        self.slots = torch.tensor(rows, device=layout.device, dtype=torch.long)
        self.block_table = layout.blocks.index_select(0, self.slots)
        pos = torch.cat([layout.steps[s:e] for s, e in zip(starts, self.lengths)])
        owners = torch.cat([self.slots[i : i + 1].expand(n) for i, n in enumerate(sizes)])
        if layout.pooled:
            indices = owners * layout.blocks.size(1) + pos // layout.block
            pages = layout.blocks.flatten().index_select(0, indices)
            self.offsets = pages.long() * layout.block + pos % layout.block
        else:
            self.offsets = owners * layout.capacity + pos
        return pos

    def prepare_fia(self, rows, step):
        width = self.ids.size(1)
        self.fia_step = min(width, step) if step else 0
        if self.fia_step and width % self.fia_step:
            self.fia_step = 1
        if not self.fia_step:
            self.fia_table = self.decode_table(rows)
            return
        self.fia_repeat = width // self.fia_step
        self.fia_table = self.decode_table(rows, self.fia_repeat)
        self.fia_pad = self.fia_table.size(0) - len(self.rows) * self.fia_repeat
        end = self.ids.numel()
        self.fia_ends = list(range(self.fia_step, end + 1, self.fia_step)) + [end] * self.fia_pad
        self.fia_lengths = self.visible_lengths()

    def visible_lengths(self):
        """The j-th group sees the prefix through its own last query only."""
        step = self.fia_step
        return [
            start + offset
            for start in self.starts
            for offset in range(step, self.ids.size(1) + 1, step)
        ] + [0] * self.fia_pad

    def decode_table(self, rows, repeat=1):
        # Empty TND sequences stabilize FIA's KV partition on the 20-core A2.
        # They own no pages, carry no queries and never write KV or GDN state.
        table = self.block_table
        if repeat > 1:
            # Only page indices repeat. Queries and physical KV stay in place.
            table = (
                table[:, None, :].expand(-1, repeat, -1).reshape(-1, table.size(-1)).contiguous()
            )
        if rows <= table.size(0):
            return table
        return torch.cat((table, table[:1].expand(rows - table.size(0), -1)))

    def rope(self, x):
        d = self.cos.size(-1)
        r = x[..., :d]
        a, b = r.chunk(2, -1)
        return torch.cat((r * self.cos + torch.cat((-b, a), -1) * self.sin, x[..., d:]), -1)


class Attention:
    def __init__(self, w, p, layout):
        c = w.cfg
        self.layout = layout
        self.heads = c.num_attention_heads // w.tp
        self.kv = max(c.num_key_value_heads // w.tp, 1)
        self.d = c.head_dim
        self.qkv = w.project(
            (p + "q_proj", 0), (p + "k_proj", 0, None, True), (p + "v_proj", 0, None, True)
        )
        self.o = w.project((p + "o_proj", 1))
        self.qnorm, self.knorm = RMS(w, p + "q_norm"), RMS(w, p + "k_norm")
        self.target_fia = not p.startswith("mtp.")
        self.prefill_qk = None
        if self.target_fia and os.getenv("QWEN_PREFILL_QK", "0") != "0":
            from .prefill_qk import load_qk

            self.prefill_qk = load_qk(self, w)
        self.fused_qk = None
        mode = os.getenv("QWEN_QK_ROPE", "0")
        if mode != "0" and not p.startswith("mtp."):
            from .fused_qk import FusedQK

            self.fused_qk = FusedQK(self, w, p, mode)
        shape = (
            (layout.num_blocks, layout.block) if layout.pooled else (layout.slots, layout.capacity)
        )
        self.k = torch.empty((*shape, self.kv, self.d), device=w.device, dtype=w.dtype)
        self.v = torch.empty_like(self.k)
        self.indexer = None
        if c.q4:
            from .qsa import QSA

            self.indexer = QSA(
                w, p + "indexer.", layout.slots, layout.capacity, layout.cos, layout.sin
            )

    def ascend(self, q, b):
        # Keep verification on the short-query FIA path. A 17-query call
        # can select a different reduction at long contexts. K/V are already
        # written, so shorten the visible prefix by one for the first call.
        if getattr(self, "target_fia", False) and getattr(b, "fia_step", 0):
            return self._ascend(q, b)
        if b.accepted is not None and q.size(1) > 16:
            first = self._ascend(q[:, :16], b, trim=q.size(1) - 16)
            tail = self._ascend(q[:, 16:], b, trim=0)
            return torch.cat((first, tail), 1)
        return self._ascend(q, b)

    def _ascend(self, q, b, trim=None):
        import torch_npu

        block = self.layout.block
        single = q.size(1) == 1 if b.sizes is None else max(b.sizes) == 1
        op = torch_npu.npu_fused_infer_attention_score
        cumulative, lengths = b.cumulative, b.lengths
        if trim is not None:
            n = q.size(1)
            cumulative = list(range(n, n * (len(lengths) + 1), n))
            lengths = [length - trim for length in lengths]
        table = b.block_table
        if getattr(self, "target_fia", False) and not b.prefill and hasattr(b, "fia_table"):
            table = b.fia_table
            if getattr(b, "fia_step", 0):
                single = b.fia_step == 1
                cumulative, lengths = b.fia_ends, b.fia_lengths
            else:
                pad = table.size(0) - len(lengths)
                cumulative = cumulative + [cumulative[-1]] * pad
                lengths = lengths + [0] * pad
        if self.layout.capture is not None:
            from functools import partial

            op = partial(self.layout.capture.attention, trim=trim)
        out, _ = op(
            query=q.flatten(0, 1).contiguous(),
            key=self.k.view(-1, block, self.kv * self.d),
            value=self.v.view(-1, block, self.kv * self.d),
            block_table=table,
            block_size=block,
            input_layout="TND",
            actual_seq_lengths=cumulative,
            actual_seq_lengths_kv=lengths,
            atten_mask=None if single else self.layout.mask,
            sparse_mode=0 if single else 3,
            num_heads=self.heads,
            num_key_value_heads=self.kv,
            scale=self.d**-0.5,
        )
        return out.view_as(q)

    def reference(self, q, b):
        # Bound the memory used by chunked prompts even without a fused kernel.
        results = []
        queries = q.unbind(0) if b.sizes is None else q[0].split(b.sizes)
        for i, (row, start, query) in enumerate(zip(b.rows, b.starts, queries)):
            blocks = []
            for j in range(0, query.size(0), 256):
                qi = query[j : j + 256].transpose(0, 1)
                end = start + j + qi.size(1)
                if self.layout.pooled and query.size(0) == 1:
                    # Draft windows compact only the read view. The absolute
                    # start still addresses RoPE and KV writes, and may reach
                    # unused table columns or stale positions in a tail page.
                    end = b.lengths[i]
                mask = None
                if qi.size(1) > 1:
                    steps = self.layout.steps
                    mask = steps[None, :end] <= steps[start + j : end, None]

                def kv(cache, row=row, end=end, i=i):
                    if self.layout.pooled:
                        indices = b.block_table[i, : math.ceil(end / self.layout.block)].long()
                        prefix = cache.index_select(0, indices).flatten(0, 1)[:end]
                    else:
                        prefix = cache[row, :end]
                    return prefix.transpose(0, 1).repeat_interleave(self.heads // self.kv, 0)

                y = F.scaled_dot_product_attention(qi, kv(self.k), kv(self.v), attn_mask=mask)
                blocks.append(y.transpose(0, 1))
            results.append(torch.cat(blocks))
        return torch.stack(results) if b.sizes is None else torch.cat(results).unsqueeze(0)

    def write_kv(self, k, v, b):
        """Append projected keys and values, even when no query consumes them yet."""
        k = b.rope(self.knorm(k.unflatten(-1, (self.kv, self.d))))
        self.store_kv(k, v, b)

    def store_kv(self, k, v, b):
        if k.device.type == "npu":
            import torch_npu

            torch_npu.npu_scatter_pa_kv_cache(
                key=k.reshape(-1, self.kv, self.d).contiguous(),
                value=v.reshape(-1, self.kv, self.d).contiguous(),
                key_cache=self.k.view(-1, self.layout.block, self.kv, self.d),
                value_cache=self.v.view(-1, self.layout.block, self.kv, self.d),
                slot_mapping=b.offsets,
                cache_mode="Norm",
            )
        else:
            self.k.flatten(0, 1).index_copy_(0, b.offsets, k.flatten(0, 1))
            self.v.flatten(0, 1).index_copy_(0, b.offsets, v.reshape(-1, self.kv, self.d))

    def __call__(self, x, b):
        return self.projected(self.qkv(x), b, x)

    def projected(self, qkv, b, x=None, *, after_kv=None):
        pre = getattr(self, "prefill_qk", None)
        if pre is not None and b.prefill and 2048 <= b.ids.numel() <= 32768:
            from .prefill_qk import project

            parts = project(self, pre, qkv, b)
            if parts is not None:
                q, k, v, gate = parts
                self.store_kv(k, v, b)
                if after_kv is not None:
                    return after_kv(q, gate)
                out = self.ascend(q, b)
                return self.o((out * gate.sigmoid()).flatten(-2))
        op = getattr(self, "fused_qk", None)
        if op is not None and (not b.prefill or op.prefill):
            q, k, v, gate = op(qkv, b.positions)
            self.store_kv(k, v, b)
            if after_kv is not None:
                return after_kv(q, gate)
            out = self.ascend(q, b)
            return self.o((out * gate.sigmoid()).flatten(-2))
        qg, k, v = qkv.split((self.heads * 2 * self.d, self.kv * self.d, self.kv * self.d), -1)
        q, gate = qg.unflatten(-1, (self.heads, 2 * self.d)).chunk(2, -1)
        q = b.rope(self.qnorm(q))
        self.write_kv(k, v, b)
        if after_kv is not None:
            return after_kv(q, gate)
        if self.indexer:
            out = self.indexer(x, q, self.k, self.v, b.rows, b.starts)
        elif qkv.device.type == "npu":
            out = self.ascend(q, b)
        else:
            out = self.reference(q, b)
        return self.o((out * gate.sigmoid()).flatten(-2))


class Delta:
    def __init__(self, w, p, layout):
        c = w.cfg
        self.layout = layout
        self.eps = c.rms_norm_eps
        self.gate = "sigmoid" if getattr(c, "output_gate_type", None) == "sigmoid" else "silu"
        heads = c.linear_num_value_heads // w.tp
        dk, dv = c.linear_key_head_dim, c.linear_value_head_dim
        kdim = c.linear_num_key_heads * dk
        vdim = c.linear_num_value_heads * dv
        parts = (kdim, kdim, vdim)
        self.channels = sum(parts) // w.tp
        self.proj = w.project((p + "in_proj_qkv", 0, parts), (p + "in_proj_z", 0))
        self.split_proj = None
        if os.getenv("QWEN_GDN_SPLIT") == "1":
            if self.proj.scale is None:
                raise ValueError("QWEN_GDN_SPLIT requires W8A8 GDN projections")
            from .gdn import SplitProjection

            self.split_proj = SplitProjection(
                w.project((p + "in_proj_qkv", 0, parts)), w.project((p + "in_proj_z", 0))
            )
        self.ab = w.project((p + "in_proj_a", 0), (p + "in_proj_b", 0))
        self.ab_direct = os.getenv("QWEN_AB_DIRECT") == "1"
        self.ab_nz = None
        mode = os.getenv("QWEN_AB_NZ", "0")
        if mode not in ("0", "1"):
            raise ValueError("QWEN_AB_NZ must be 0 or 1")
        if mode == "1":
            weight = self.ab.weight
            if not (
                w.tp == 4
                and weight.device.type == "npu"
                and weight.dtype == torch.bfloat16
                and weight.shape == (24, 5120)
                and self.ab.scale is None
                and self.ab_direct
                and os.getenv("QWEN_GDN_FULL") != "1"
            ):
                raise ValueError("QWEN_AB_NZ requires TP4 NPU BF16 [24,5120] and QWEN_AB_DIRECT")
            import torch_npu

            # Keep the original BF16 weights for prefill and single-step checks.
            self.ab_nz = torch_npu.npu_format_cast(F.pad(weight, (0, 0, 0, 8)).t().contiguous(), 29)
        self.output = w.project((p + "out_proj", 1))
        conv = w.part(w.raw(p + "conv1d.weight"), 0, parts).to(w.device, w.dtype)
        self.conv = conv.transpose(0, 2).contiguous().transpose(0, 2)
        self.a_log = w.part(w.tensor(p + "A_log", torch.float32)).contiguous()
        self.dt = w.part(w.tensor(p + "dt_bias", torch.float32)).contiguous()
        self.norm = w.tensor(p + "norm.weight")
        pages = layout.slots * (1 + layout.draft)
        self.history = torch.empty(
            (pages, conv.size(-1) - 1 + min(layout.draft, 16), self.channels),
            device=w.device,
            dtype=w.dtype,
        )
        self.state = torch.empty((pages, heads, dk, dv), device=w.device, dtype=layout.ssm_dtype)
        self.full = prepare_full(self)
        self.pack30 = None
        if (
            os.getenv("QWEN_PACK30") == "1"
            and self.full is None
            and layout.backend == "infer_ops"
            and w.device.type == "npu"
            and w.tp == 4
            and w.dtype == torch.bfloat16
            and not layout.q4
            and self.gate == "silu"
            and self.channels == 2560
            and self.ab.weight.shape == (24, 5120)
        ):
            from pack30 import Packer

            self.pack30 = Packer()
        self.qkv17 = None
        if os.getenv("QWEN_QKV17") == "1":
            if self.full is not None or self.split_proj is not None:
                raise ValueError("QWEN_QKV17 conflicts with QWEN_GDN_FULL and QWEN_GDN_SPLIT")
            from qkv17 import Projection

            self.qkv17 = Projection(self.proj, self.channels)

    def project_ab(self, x, batch):
        """Keep the narrow BF16 projection on the single-token reduction path."""
        packed = getattr(self, "ab_nz", None)
        count = x.shape[0] * x.shape[1]
        if (
            packed is not None
            and batch.accepted is not None
            and count in (8, 16, 24, 32, 40, 48, 56, 64, 96, 128)
        ):
            rows = x.flatten(0, 1)
            if count <= 48:
                ab = torch.mm(rows, packed)
            else:
                ab = rows.new_empty((count, 32))
                for src, dst in zip(rows.split(48), ab.split(48), strict=True):
                    torch.mm(src, packed, out=dst)
            return ab.view(*x.shape[:2], 32)[..., :24]
        # On TP4 27B the [24,5120] matmul can change a rounded A or B at
        # 64+ rows. Split just this projection. Convolution and state still
        # consume the original, unbroken verification packets.
        if (
            batch.accepted is not None
            and x.shape[0] * x.shape[1] > 48
            and self.ab.weight.shape == (24, 5120)
            and self.ab.weight.dtype == torch.bfloat16
        ):
            rows = x.flatten(0, 1)
            if getattr(self, "ab_direct", False):
                # A/B are bias-free BF16 matrices. Keep the same row tiles
                # and let GEMM fill the destination without a device concat.
                ab = rows.new_empty((rows.size(0), self.ab.weight.size(0)))
                for src, dst in zip(rows.split(48), ab.split(48), strict=True):
                    torch.mm(src, self.ab.weight.t(), out=dst)
            else:
                ab = torch.cat([self.ab(part) for part in rows.split(48)])
            return ab.view(*x.shape[:2], -1)
        return self.ab(x)

    def input_projection(self, b):
        if b.prefill and self.qkv17 is not None and self.qkv17.eligible(b.ids.numel()):
            return self.qkv17
        if self.split_proj is not None and b.prefill and b.ids.numel() >= 512:
            return self.split_proj
        return self.proj

    def _rs_output(self, y, pad):
        """Write BF16 output directly into the real prefix of a TP4 RS buffer."""
        rows = y.flatten(0, 1)
        n = rows.size(0)
        if not n or not 1 <= pad <= 3 or (n + pad) % 4:
            raise ValueError("Expected a TP4 tail of 1..3 rows")
        if self.output.scale is not None or self.output.weight.dtype != torch.bfloat16:
            return self.output(y)
        # Preserve GEMM M, K and N. Only the output allocation is enlarged.
        # A second full-width cat would reread and rewrite every real row.
        weight = self.output.weight
        dst = rows.new_empty((n + pad, weight.size(0)))
        torch.mm(rows, weight.t(), out=dst[:n])
        dst[n:].copy_(dst[n - 1 : n])
        return dst

    def __call__(self, x, b, *, qkvz=None, ab=None, rs_pad=0):
        if b.fresh is not None and b.gdn_reads is None:
            self.history.index_fill_(0, b.fresh, 0)
            self.state.index_fill_(0, b.fresh, 0)
        if self.full is not None and not b.prefill and (b.accepted is not None or x.size(1) == 1):
            return self.output(self.full(x, b.pages, b.accepted))
        if qkvz is None:
            qkvz = self.input_projection(b)(x)
        if isinstance(qkvz, tuple):
            qkv, z = qkvz
        else:
            qkv, z = qkvz[..., : self.channels], qkvz[..., self.channels :]
        if ab is None:
            ab = self.project_ab(x, b)
        a, beta = ab.chunk(2, -1)
        packer = getattr(self, "pack30", None)
        if packer is not None:
            packed = packer(qkvz, ab, b)
            if packed is not None:
                qkv, z, a, beta = packed
        if getattr(b, "verify_pair", None) is not None:
            other, bridge, index = b.verify_pair

            def window(lo, hi, pages, accepted):
                return gdn(
                    qkv[:, lo:hi],
                    z[:, lo:hi],
                    a[:, lo:hi],
                    beta[:, lo:hi],
                    self.conv,
                    self.a_log,
                    self.dt,
                    self.norm,
                    self.history,
                    self.state,
                    pages,
                    eps=self.eps,
                    backend=self.layout.backend,
                    accepted=accepted,
                    gate=self.gate,
                )

            left = window(0, 16, b.pages, b.accepted)
            # The right bank's read cursor is column 16. Seed only the raw
            # convolution halo, keeping both left-bank checkpoints and history.
            taps = self.conv.size(-1) - 1
            self.history[:, 16 : 16 + taps].index_copy_(0, index, qkv[:, 16 - taps : 16])
            right = window(16, qkv.size(1), other, bridge)
            return self.output(torch.cat((left, right), dim=1))
        y = gdn(
            qkv,
            z,
            a,
            beta,
            self.conv,
            self.a_log,
            self.dt,
            self.norm,
            self.history,
            self.state,
            b.pages,
            eps=self.eps,
            backend=self.layout.backend,
            accepted=b.accepted,
            gate=self.gate,
            sizes=b.sizes,
            read_pages=b.gdn_reads,
            group_tokens=self.layout.gdn_group_tokens,
        )
        return self._rs_output(y, rs_pad) if rs_pad else self.output(y)

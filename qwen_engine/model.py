"""Tensor-parallel text decoder and one-layer Qwen multi-token proposer."""

import os
from copy import copy

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .attention import RMS, Attention, Batch, Delta, Layout
from .greedy import FlatTop1, TiledHead, align_rows
from .greedy import prepare as prepare_greedy
from .linear import swiglu
from .lookup import Lookup
from .moe import routed_experts
from .weights import Weights


class FeedForward:
    def __init__(self, w, p):
        self.c = c = w.cfg
        if c.num_experts:
            self.router = w.tensor(p + "gate.weight")
            self.shared_gate = w.tensor(p + "shared_expert_gate.weight")
            self.up, self.down, self.s1, self.s2 = w.experts(p + "experts.")
            p += "shared_expert."
        self.gate_up = w.project((p + "gate_proj", 0), (p + "up_proj", 0))
        self.out = w.project((p + "down_proj", 1))
        self.decode_gate = None
        mode = os.getenv("QWEN_GATE18", "0")
        if mode != "0":
            if mode != "17" or c.num_experts or c.q4 or w.tp != 4:
                raise ValueError("QWEN_GATE18=17 requires a dense Qwen3.x TP4 model")
            import gate18

            if not gate18.eligible(1, self.gate_up):
                raise ValueError("QWEN_GATE18 requires a packed W8A8 [8704,5120] projection")
            self.decode_gate = gate18.prepare()

    def __call__(self, x):
        if self.decode_gate is not None and x.numel() <= 32 * 5120:
            import torch_npu

            # Preserve the packed projection's dynamic quantization, including
            # its BF16 round before SwiGLU. The down projection stays unchanged.
            q, step = torch_npu.npu_dynamic_quant(
                x.reshape(-1, x.size(-1)).contiguous(), dst_type=torch.int8
            )
            gate = self.gate_up
            h = self.decode_gate(q, gate.weight, gate.scale, step.reshape(-1), 0, 17)
            return self.out(h.view(*x.shape[:-1], 4352))
        y = self.out(swiglu(self.gate_up(x)))
        if self.c.num_experts:
            routed = routed_experts(
                x,
                self.router,
                self.up,
                self.down,
                self.c.num_experts_per_tok,
                normalize=self.c.norm_topk_prob,
                gate_up_scale=self.s1,
                down_scale=self.s2,
            )
            y = routed + y * F.linear(x, self.shared_gate).sigmoid()
        return y


class Layer:
    def __init__(self, w, p, kind, layout, number=None):
        self.tp = w.tp
        self.q4 = w.cfg.q4
        self.ple = None
        if self.q4:
            from .qwen4 import PLE, Hyper

            self.pre = Hyper(w, p + "attn_hyper_connection.")
            self.post = Hyper(w, p + "mlp_hyper_connection.")
            if number in w.cfg.ple_layer_ids:
                self.ple = PLE(w, p + "ple.", w.cfg.ple_layer_ids.index(number), layout.slots)
        else:
            self.pre = RMS(w, p + "input_layernorm")
            self.post = RMS(w, p + "post_attention_layernorm")
        self.attn = (
            Delta(w, p + "linear_attn.", layout)
            if kind == "linear_attention"
            else Attention(w, p + "self_attn.", layout)
        )
        self.mlp = FeedForward(w, p + "mlp.")

    def add(self, x, y, gate=None):
        if self.tp > 1:
            dist.all_reduce(y)
        if gate is not None:
            y = (y.unsqueeze(-2) * gate.unsqueeze(-1)).flatten(-2)
        return x + y

    def __call__(self, x, b):
        if self.q4:
            if self.ple:
                x = x + self.ple(x, b.ids, b.slots, b.starts)
            h, g = self.pre(x)
            x = self.add(x, self.attn(h, b), g)
            h, g = self.post(x)
            return self.add(x, self.mlp(h), g)
        x = self.add(x, self.attn(self.pre(x), b))
        return self.add(x, self.mlp(self.post(x)))


class Model:
    def __init__(
        self,
        path,
        *,
        device="cpu",
        dtype=torch.float32,
        slots=1,
        max_length=4096,
        draft=0,
        gdn_backend="auto",
        ssm_dtype=torch.float32,
        nz=True,
        kv_tokens=None,
        mtp_prefill_kv=None,
        lookup=None,
        mtp_steps=None,
        dspark=None,
    ):
        p2p_mode = os.getenv("QWEN_P2P_QUANT")
        if p2p_mode in ("attn", "dual") and os.getenv("QWEN_P2P_DECODE") != "1":
            raise ValueError("Attention P2P quantization needs QWEN_P2P_DECODE=1")
        if p2p_mode == "dual" and os.getenv("QWEN_GDN_FULL") == "1":
            raise ValueError("QWEN_P2P_QUANT=dual conflicts with QWEN_GDN_FULL")
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.tp = dist.get_world_size() if dist.is_initialized() else 1
        w = Weights(path, device, dtype, self.rank, self.tp, nz)
        self.cfg = c = w.cfg
        self.device = w.device
        self.max_length = max_length
        if not 0 < max_length <= c.max_position_embeddings or slots < 1:
            raise ValueError("Invalid context or slot count")
        lookup_only = os.getenv("QWEN_LOOKUP", "0") == "1" if lookup is None else lookup
        self.dspark = None
        lead = int(os.getenv("QWEN_DSPARK_LEAD", "0"))
        self.spark_route = int(os.getenv("QWEN_DSPARK_ROUTE", "0"))
        if self.spark_route and (dspark is None or draft != 7 or lead or abs(self.spark_route) > 8):
            raise ValueError("QWEN_DSPARK_ROUTE requires DSpark7 without a fixed MTP lead, ±1..8")
        if lead and (dspark is None or lead not in (1, 2) or lead >= draft):
            raise ValueError("QWEN_DSPARK_LEAD needs 1 or 2 positions and a nonempty DSpark tail")
        if dspark is not None:
            if (
                lookup_only
                or mtp_steps
                or os.getenv("QWEN_MTP_STEPS")
                or c.q4
                or c.num_experts
                or not 1 <= draft <= 16
            ):
                raise ValueError(
                    "DSpark needs a dense Qwen3.x model and no MTP or lookup-only mode"
                )
            mtp_steps = draft if self.spark_route else lead
        elif lookup_only:
            if not 1 <= draft <= 16:
                raise ValueError("QWEN_LOOKUP needs --mtp 1..16")
            mtp_steps = 0
        else:
            if mtp_steps is None:
                mtp_steps = os.getenv("QWEN_MTP_STEPS")
            if mtp_steps is not None:
                mtp_steps = int(mtp_steps)
                if not 1 <= mtp_steps <= draft:
                    raise ValueError("QWEN_MTP_STEPS must be between 1 and --mtp")
            else:
                mtp_steps = draft
        # The MTP lead and the parallel suffix share the target packet, but
        # their KV caches and their position conventions remain independent.
        self.mtp_steps = mtp_steps
        self.proposal_steps = draft if dspark is not None else mtp_steps
        if dspark is not None:
            draft = int(os.getenv("QWEN_DSPARK_CAPACITY", str(draft)))
            if draft < self.proposal_steps:
                raise ValueError("DSpark capacity must cover all parallel proposals")
        self.lookup = self.proposal_steps < draft
        self.expand = os.getenv("QWEN_LOOKUP_EXPAND") == "1"
        self.expand_batch = int(os.getenv("QWEN_LOOKUP_EXPAND_BATCH", "2"))
        self.expand_percent = int(os.getenv("QWEN_LOOKUP_EXPAND_PERCENT", "0"))
        self.post_lead = int(os.getenv("QWEN_LOOKUP_POST_LEAD", "0"))
        if self.post_lead and not (self.expand and 1 <= self.post_lead <= 16):
            raise ValueError("QWEN_LOOKUP_POST_LEAD needs 1..16 and QWEN_LOOKUP_EXPAND=1")
        self.mid_min = int(os.getenv("QWEN_LOOKUP_MID", "0"))
        self.mid_after = int(os.getenv("QWEN_LOOKUP_MID_AFTER", "0"))
        if self.mid_min and not (
            self.expand
            and draft == 31
            and self.proposal_steps == 7
            and 1 <= self.mid_min <= 16
            and not self.post_lead
        ):
            raise ValueError(
                "QWEN_LOOKUP_MID needs 1..16, dynamic 7/31 and QWEN_LOOKUP_POST_LEAD=0"
            )
        if self.mid_after and not (self.mid_min and 1 <= self.mid_after <= 7):
            raise ValueError("QWEN_LOOKUP_MID_AFTER needs 1..7 and QWEN_LOOKUP_MID")
        self.row_lookup = int(os.getenv("QWEN_LOOKUP_ROW", "0"))
        if self.row_lookup and not (self.expand and 8 <= self.row_lookup <= 16):
            raise ValueError("QWEN_LOOKUP_ROW needs 8..16 and QWEN_LOOKUP_EXPAND=1")
        self.lookup_streak = int(os.getenv("QWEN_LOOKUP_STREAK", "0"))
        if self.lookup_streak and not (
            1 <= self.lookup_streak <= draft
            and self.row_lookup
            and not self.mid_min
            and not self.post_lead
        ):
            raise ValueError(
                "QWEN_LOOKUP_STREAK needs 1..draft, QWEN_LOOKUP_ROW, "
                "QWEN_LOOKUP_MID=0 and QWEN_LOOKUP_POST_LEAD=0"
            )
        if self.expand:
            if not (2 <= self.expand_batch <= 8 and 0 <= self.expand_percent <= 100):
                raise ValueError(
                    "QWEN_LOOKUP_EXPAND_BATCH must be 2..8 and QWEN_LOOKUP_EXPAND_PERCENT must be 0..100"
                )
            if not 0 < self.proposal_steps < draft or c.num_experts or c.q4:
                raise ValueError(
                    "QWEN_LOOKUP_EXPAND needs dense Qwen3.x and 0 < proposal steps < draft"
                )
            if int(os.getenv("QWEN_LOOKUP_ANCHOR", "0")):
                raise ValueError("QWEN_LOOKUP_EXPAND requires QWEN_LOOKUP_ANCHOR=0")
        if self.lookup and (c.q4 or c.vocab_size > 0x110000):
            raise ValueError("QWEN_LOOKUP needs Qwen3.x, vocab <= 0x110000")
        if draft == 31:
            if (
                not self.expand
                or self.proposal_steps > 15
                or self.expand_batch > 4
                or os.getenv("QWEN_GDN_FULL") == "1"
            ):
                raise ValueError(
                    "31 drafts require dynamic width, at most 15 proposal steps, <=4 wide rows and ordinary GDN"
                )
        elif not 0 <= draft <= 16:
            raise ValueError("MTP needs 0..16 drafts or two verification windows")
        if mtp_steps and (
            c.q4
            or "mtp.fc.weight" not in w.names
            or getattr(c, "mtp_use_dedicated_embeddings", False)
        ):
            raise ValueError("MTP needs Qwen3.5-compatible shared embeddings and mtp.* weights")
        self.layout = Layout(w, slots, max_length, draft, gdn_backend, ssm_dtype, kv_tokens)
        self.sequence_threshold = int(os.getenv("QWEN_SEQUENCE_MIN_TOKENS", "0"))
        if self.sequence_threshold and (
            self.tp == 1 or c.q4 or c.num_experts or self.sequence_threshold < 1
        ):
            raise ValueError("Sequence parallel prefill requires dense Qwen3.x and TP > 1")
        self.overlap_threshold = int(os.getenv("QWEN_OVERLAP_MIN_TOKENS", "0"))
        self.overlap_serial = os.getenv("QWEN_OVERLAP_SERIAL", "0") == "1"
        if self.overlap_threshold and (
            self.overlap_threshold < 1
            or self.tp < 2
            or c.q4
            or c.num_experts
            or self.sequence_threshold
        ):
            raise ValueError(
                "Overlapped prefill requires dense Qwen3.x, TP > 1 and sequence parallelism off"
            )
        self.embed = w.tensor("embed_tokens.weight")
        if self.embed.shape != (c.vocab_size, c.hidden_size):
            raise ValueError("Embedding shape disagrees with config.json")
        self.layers = [
            Layer(w, f"layers.{i}.", kind, self.layout, i + 1)
            for i, kind in enumerate(c.layer_types)
        ]
        if c.q4:
            from .qwen4 import Hyper

            self.norm = Hyper(w, "hyper_connection_mixer.", combine=False)
        else:
            self.norm = RMS(w, "norm")
        head = "embed_tokens" if getattr(c, "tie_word_embeddings", False) else "lm_head"
        self.head = w.project((head, 0))
        self.draft_head = None
        if mtp_steps:
            self.draft_vocab = int(os.getenv("QWEN_MTP_VOCAB", "0")) or c.vocab_size
            self.draft_head = (
                self.head.proposal_head(nz=nz)
                if self.draft_vocab == c.vocab_size
                else w.proposal_prefix(head, self.draft_vocab)
            )
        self.draft = draft
        self.graphs = {}
        self.mtp_kv = None
        self.mtp_tail = os.getenv("QWEN_MTP_TAIL", "0") == "1" and bool(mtp_steps)
        if mtp_steps:
            self.h_norm = RMS(w, "mtp.pre_fc_norm_hidden")
            self.e_norm = RMS(w, "mtp.pre_fc_norm_embedding")
            self.fc = w.project(("mtp.fc",))
            self.predictor = Layer(w, "mtp.layers.0.", "full_attention", self.layout)
            self.mtp_norm = RMS(w, "mtp.norm")
            if mtp_prefill_kv is None:
                mtp_prefill_kv = os.getenv("QWEN_MTP_PREFILL_KV", "0") == "1"
            if self.mtp_tail and not mtp_prefill_kv:
                raise ValueError("QWEN_MTP_TAIL requires QWEN_MTP_PREFILL_KV=1")
            if mtp_prefill_kv:
                # Repack once. Slicing the packed QKV matrix would break NZ layout.
                p = "mtp.layers.0.self_attn."
                self.mtp_kv = w.project(
                    (p + "k_proj", 0, None, True), (p + "v_proj", 0, None, True)
                )

        self.direct = int(os.getenv("QWEN_LOOKUP_DIRECT", "0"))
        if self.direct == 1:
            self.direct = 16
        if self.direct and not (
            8 <= self.direct <= 16
            and ((self.expand and self.mtp_kv is not None) or (self.lookup and dspark is not None))
        ):
            raise ValueError(
                "QWEN_LOOKUP_DIRECT needs 1 (16) or 8..16 and either DSpark history "
                "or QWEN_LOOKUP_EXPAND=1 with QWEN_MTP_PREFILL_KV=1"
            )
        self.direct_full = os.getenv("QWEN_LOOKUP_DIRECT_FULL", "0") == "1"
        if self.direct_full and not self.direct:
            raise ValueError("QWEN_LOOKUP_DIRECT_FULL needs QWEN_LOOKUP_DIRECT")

        self.p2p_prefill = os.getenv("QWEN_P2P_PREFILL", "0") == "1"
        if self.p2p_prefill and os.getenv("QWEN_P2P_DECODE") != "1":
            raise ValueError("QWEN_P2P_PREFILL needs QWEN_P2P_DECODE=1")
        self.draft_window = None
        window = int(os.getenv("QWEN_MTP_WINDOW", "0"))
        late = os.getenv("QWEN_MTP_LATE_WINDOW", "0")
        if late != "0" and not window:
            raise ValueError("QWEN_MTP_LATE_WINDOW requires QWEN_MTP_WINDOW")
        if window:
            if not self.mtp_tail or self.device.type != "npu" or not self.layout.pooled:
                raise ValueError("QWEN_MTP_WINDOW needs NPU, paged KV and QWEN_MTP_TAIL")
            from .draft_window import DraftWindow

            self.draft_window = DraftWindow(self.layout, window, late=late, steps=mtp_steps)
        self.trim_history = os.getenv("QWEN_MTP_TRIM", "0") == "1"
        if self.trim_history and self.draft_window is None:
            raise ValueError("QWEN_MTP_TRIM requires QWEN_MTP_WINDOW")
        self.p2p = None
        if os.getenv("QWEN_P2P_DECODE") == "1":
            from .p2p import prepare

            self.p2p = prepare(self)
        self.mtp_p2p = bool(mtp_steps) and os.getenv("QWEN_MTP_P2P") == "1"
        if self.mtp_p2p and self.p2p is None:
            raise ValueError("QWEN_MTP_P2P requires QWEN_P2P_DECODE=1")

        self.prefill_quant = os.getenv("QWEN_PREFILL_QUANT", "0")
        gate34 = os.getenv("QWEN_GATE34", "0")
        if gate34 != "0":
            from .gate34 import prepare as prepare_gate34

            prepare_gate34(self, gate34)
        elif (
            self.prefill_quant != "0"
            and os.getenv("QWEN_GATE16", "0") != "0"
            and getattr(torch.ops.qwen_gate34, "run", None) is not None
        ):
            # A later control model in this process must not load Gate16 twice.
            from .gate34 import Combined

            self.gate34_pair = Combined()
        if self.prefill_quant != "0":
            from .overlap import prepare_quant

            self.prefill_ops = prepare_quant(self)
        self.rs_prefill = os.getenv("QWEN_RS_PREFILL", "0")
        if self.rs_prefill != "0":
            from .rs_prefill import prepare

            prepare(self)
        last = os.getenv("QWEN_RS_LAST", "0")
        if last not in ("0", "1"):
            raise ValueError("QWEN_RS_LAST must be 0 or 1")
        self.rs_last = last == "1"
        if self.rs_last:
            from .rs_last import validate

            validate(self)
        self.fia_rows = int(os.getenv("QWEN_FIA_ROWS", "0"))
        self.fia_step = int(os.getenv("QWEN_FIA_STEP", "0"))
        if self.fia_step not in (0, 1, 2, 4, 8, 16) or (self.fia_step and not self.fia_rows):
            raise ValueError("QWEN_FIA_STEP needs QWEN_FIA_ROWS=20 and a power of two up to 16")
        if self.fia_rows not in (0, 20) or (
            self.fia_rows
            and (
                self.tp != 4
                or self.cfg.q4
                or self.cfg.num_key_value_heads != 4
                or self.cfg.head_dim != 256
            )
        ):
            raise ValueError("QWEN_FIA_ROWS=20 requires the TP4 Qwen3 GQA layout")
        self.fia_wide = int(os.getenv("QWEN_FIA_WIDE", "0"))
        if self.fia_wide not in (0, 8) or (
            self.fia_wide
            and not (
                self.fia_step == 2
                and self.fia_rows == 20
                and self.draft == 31
                and self.expand
                and self.proposal_steps == 7
                and self.layout.backend == "infer_ops"
            )
        ):
            raise ValueError("QWEN_FIA_WIDE requires 8, TP4, step two, MTP7 and 32-column graphs")
        self.fia_narrow = int(os.getenv("QWEN_FIA_NARROW", "0"))
        if self.fia_narrow not in (0, 4) or (
            self.fia_narrow
            and not (
                self.fia_step == 2
                and self.fia_rows == 20
                and self.draft in (7, 31)
                and self.proposal_steps == 7
                and self.layout.backend == "infer_ops"
            )
        ):
            raise ValueError("QWEN_FIA_NARROW requires 4, TP4, step two and MTP7")
        self.flat_top1 = None
        if self.tp > 1 and os.getenv("QWEN_FLAT_TOP1") == "1":
            self.flat_top1 = FlatTop1(self.tp, slots * (1 + draft), self.device)
        self.draft_index = os.getenv("QWEN_DRAFT_INDEX") == "1"
        prepare_greedy(self, nz)
        self.rs_plan = None
        replay = os.getenv("QWEN_RS_REPLAY", "0")
        if replay != "0":
            from .rs_prefill import RSPlan

            self.rs_plan = RSPlan(self, replay)
        self.rs_period = int(os.getenv("QWEN_RS_PERIOD", "0"))
        if self.rs_period not in (0, 2, 4, 8, 12, 16, 20) or (
            self.rs_period and (self.rs_plan is None or self.rs_order != "wave")
        ):
            raise ValueError(
                "QWEN_RS_PERIOD requires 0 or 2/4/8/12/16/20 layers with an RS wave plan"
            )
        self.align_head = os.getenv("QWEN_HEAD_ALIGN", "0") == "1"
        if self.align_head and (
            isinstance(self.head, TiledHead)
            or self.head.weight.dtype != torch.bfloat16
            or self.cfg.q4
            or self.tp != 4
            or self.cfg.hidden_size != 5120
            or self.head.weight.size(0) != 62080
            or max(n * max(self.decode_widths(n)) for n in range(1, slots + 1)) > 128
        ):
            raise ValueError(
                "QWEN_HEAD_ALIGN requires an untiled TP4 BF16 27B target head with at most 128 rows"
            )
        mm22 = os.getenv("QWEN_MM22", "0")
        if mm22 not in ("0", "stream"):
            raise ValueError("QWEN_MM22 must be 0 or stream")
        if mm22 == "stream":
            from mm22 import prepare_target

            self.mm22 = prepare_target(self)

        if dspark is not None:
            from .dspark import DSpark

            if (
                self.sequence_threshold
                or (self.overlap_threshold and self.rs_prefill == "0")
                or (self.rs_last and not mtp_steps)
            ):
                raise ValueError("DSpark requires ordinary prefill or RS prefill without RS_LAST")
            self.dspark = DSpark(self, dspark)
            if self.rs_last and max(self.dspark.taps) >= len(self.layers) - 1:
                raise ValueError("DSpark needs hidden states before the trimmed last layer")
            if self.spark_route and self.mtp_kv is None:
                raise ValueError("QWEN_DSPARK_ROUTE needs QWEN_MTP_PREFILL_KV=1 for refresh")

    def decode_widths(self, batch):
        if not self.expand:
            return (self.draft + 1,)
        narrow = self.proposal_steps + 1
        if self.mid_min and batch <= self.expand_batch:
            return (narrow, 16, self.draft + 1)
        return (narrow, self.draft + 1) if batch <= self.expand_batch else (narrow,)

    def forward(self, b):
        # Only target verification / one-token decode can use the small GEMM.
        # A captured graph retains this choice. The scheduler owns one model thread.
        mm22 = getattr(self, "mm22", None)
        if mm22 is None or b.prefill or b.ids.numel() > 32:
            return self._forward(b)
        mm22.active = True
        try:
            return self._forward(b)
        finally:
            mm22.active = False

    def _forward(self, b):
        spark = getattr(self, "dspark", None)
        if spark is None:
            return self._target(b)
        b.taps = []
        try:
            result = self._target(b)
            spark.write_context(b.taps, b)
            return result
        finally:
            del b.taps
            if hasattr(b, "ds_context"):
                del b.ds_context

    def _target(self, b):
        x = F.embedding(b.ids, self.embed)
        if getattr(self, "fia_rows", 0) and not b.prefill and b.sizes is None:
            step = self.fia_step
            # Only change the grouping inside a verified packet. The proposal
            # width, physical pages and causal mask retain their original roles.
            if b.ids.size(0) in (3, 4) and b.accepted is not None:
                if b.ids.size(1) == 32:
                    step = getattr(self, "fia_wide", 0) or step
                elif b.ids.size(1) == 8:
                    step = getattr(self, "fia_narrow", 0) or step
            b.prepare_fia(self.fia_rows, step)
        if self.p2p is not None and (
            not b.prefill or (self.p2p_prefill and self.p2p.fits_prompt(b))
        ):
            return self.p2p.forward(self, x, b)
        if (
            self.overlap_threshold
            and b.prefill
            and b.accepted is None
            and self.layout.capture is None
            and b.ids.numel() >= self.overlap_threshold
            and (len(b.rows) > 1 or b.ids.size(1) >= 256)
        ):
            if self.rs_prefill != "0":
                from .rs_prefill import forward
            else:
                from .overlap import forward

            return forward(self, x, b)
        if (
            self.sequence_threshold
            and b.ids.size(1) > 17
            and b.ids.numel() >= self.sequence_threshold
            and b.ids.numel() % self.tp == 0
        ):
            from .sequence import forward

            return forward(self, x, b)
        if self.cfg.q4:
            x = x.repeat(1, 1, self.cfg.hc_count)
        for i, layer in enumerate(self.layers):
            x = layer(x, b)
            if getattr(self, "dspark", None) is not None and i in self.dspark.taps:
                b.taps.append(x)
        return self.norm(x)

    def top1(self, h, *, proposal=False):
        # Target prefill, verification and target graphs always use self.head.
        head = self.draft_head if proposal else self.head
        if not proposal and getattr(self, "align_head", False):
            x, n = align_rows(h)
            values, ids = head(x)[:n].view(*h.shape[:-1], -1).max(-1)
        else:
            values, ids = head.top1(h) if isinstance(head, TiledHead) else head(h).max(-1)
        if self.tp == 1:
            return ids
        vocab = self.draft_vocab if proposal else self.cfg.vocab_size
        if self.flat_top1 is not None:
            return self.flat_top1(values, ids, vocab // self.tp)
        # Transfer two scalars per position per rank instead of the full vocabulary.
        pair = torch.stack((values.float(), ids.float()), -1).reshape(-1, 2)
        full = pair.new_empty(self.tp * pair.size(0), 2)
        dist.all_gather_into_tensor(full, pair)
        scores, tokens = full.view(self.tp, -1, 2).unbind(-1)
        ranks = scores.argmax(0, keepdim=True)
        winner = tokens.gather(0, ranks).long() + ranks * (vocab // self.tp)
        return winner.reshape(ids.shape)

    def _shifted_input(self, h, b):
        return self.fc(torch.cat((self.e_norm(F.embedding(b.ids, self.embed)), self.h_norm(h)), -1))

    def _refresh_tail(self, h, b):
        x = self._shifted_input(h, b)
        kv = self.mtp_kv(self.predictor.pre(x))
        self.predictor.attn.write_kv(*kv.chunk(2, -1), b)
        return x

    def predict_step(
        self,
        h,
        b,
        last,
        *,
        kv_prefill=False,
        tail_counts=None,
        draft_table=None,
        kv_batches=None,
        draft_step=0,
        refreshed=False,
    ):
        # The target tower still evaluates every query. Only the one-layer
        # MTP cache may skip keys and values that cannot be read in the future.
        if kv_prefill and getattr(self, "trim_history", False) and b.sizes is None:
            size = b.ids.size(1)
            segments = self.draft_window.history_segments(b.starts, size)
            if segments != [(0, size)]:
                for begin, end in segments:
                    segment = Batch(
                        self.layout, b.ids[:, begin:end], b.rows, [s + begin for s in b.starts]
                    )
                    final = end == size and last is not None
                    result = self.predict_step(
                        h[:, begin:end], segment, last - begin if final else None, kv_prefill=True
                    )
                return result
        if refreshed and (tail_counts is None or kv_prefill):
            raise ValueError("A refreshed input is valid only inside the bound tail graph")
        if refreshed:
            x = h
        elif tail_counts is not None:
            x = self._refresh_tail(h, b)
        else:
            x = self._shifted_input(h, b)
        if tail_counts is not None:
            # Only the last accepted query launches the full MTP layer. Earlier
            # shifted inputs are visible exclusively through their keys/values.
            # Speculative writes beyond the end are masked and overwritten.
            b = copy(b)
            batch, width = b.ids.shape
            b.starts = [s + n - 1 for s, n in zip(b.starts, tail_counts, strict=True)]
            b.lengths = [s + 1 for s in b.starts]
            b.cumulative = list(range(1, batch + 1))
            if self.draft_index and batch <= self.layout.steps.numel():
                # Reuse one flattened row index for every tensor at the tail.
                index = torch.add(last, self.layout.steps[:batch], alpha=width)

                def select(t):
                    return t.flatten(0, 1).index_select(0, index).unsqueeze(1)

                b.ids, b.offsets = select(b.ids), b.offsets.index_select(0, index)
                b.cos, b.sin, x = select(b.cos), select(b.sin), select(x)
            else:
                index = last[:, None]
                b.ids = b.ids.gather(1, index)
                b.offsets = b.offsets.view(batch, width).gather(1, index).flatten()
                b.cos = b.cos.gather(1, index[:, :, None, None].expand(-1, 1, 1, b.cos.size(-1)))
                b.sin = b.sin.gather(1, index[:, :, None, None].expand(-1, 1, 1, b.sin.size(-1)))
                x = x.gather(1, index[:, :, None].expand(-1, 1, x.size(-1)))
        elif kv_prefill:
            # A single-layer MTP reads earlier tokens only through its KV cache.
            # Preserve the full FC shape and exactly the same shifted embeddings.
            n = b.ids.size(1) - int(last is not None)
            if n:
                if kv_batches is not None:
                    # The singleton prefill graph already owns the exact
                    # history and last query metadata for this segment.
                    prefix = kv_batches[0]
                else:
                    prefix = (
                        b if last is None else Batch(self.layout, b.ids[:, :n], b.rows, b.starts)
                    )
                kv = self.mtp_kv(self.predictor.pre(x[:, :n]))
                self.predictor.attn.write_kv(*kv.chunk(2, -1), prefix)
            if last is None:
                return None, None
            if n:
                if kv_batches is not None:
                    b = kv_batches[1]
                else:
                    b = Batch(self.layout, b.ids[:, -1:], b.rows, [end - 1 for end in b.lengths])
                x = x[:, -1:].contiguous()
        if getattr(self, "draft_window", None) is not None and last is not None:
            window = self.draft_window.for_step(draft_step)
            b = window.bind(b, None, table_view=draft_table)
        if self.mtp_p2p and last is not None and b.ids.size(1) <= self.draft + 1:
            # The ring is sized for decode only. A long prefill without the
            # KV-only fast path keeps its regular HCCL reductions.
            y = self.p2p.predict(self, x, b, last)
            return y, self.top1(y, proposal=True)
        y = self.predictor(x, b)
        if last is None:
            return None, None
        if b.ids.size(1) > 1:
            y = y.gather(1, last[:, None, None].expand(-1, 1, y.size(-1)))
        y = self.mtp_norm(y)
        return y, self.top1(y, proposal=True)

    def _prime_packed_history(self, h, b):
        # Keep only the adjacent pairs (hidden[t], input[t+1]) from each
        # request. Its final hidden state is paired with the sampled token
        # separately. Length-one tails contribute no history to this launch.
        rows, starts, sizes, hidden, shifted = [], [], [], [], []
        for row, start, size, end in zip(b.rows, b.starts, b.sizes, b.cumulative, strict=True):
            if size > 1:
                rows.append(row)
                starts.append(start)
                sizes.append(size - 1)
                hidden.append(h[:, end - size : end - 1])
                shifted.append(b.ids[:, end - size + 1 : end])
        if rows:
            history = Batch(
                self.layout, torch.cat(shifted, 1), rows, starts, prefill=True, lengths=sizes
            )
            self.predict_step(torch.cat(hidden, 1), history, None, kv_prefill=True)

    def refresh(self, hidden, shifted, batch, target):
        """Write shifted MTP KV without running a speculative rollout."""
        graph = self.graphs.get(("refresh", *shifted.shape))
        if graph is not None and graph.target is target:
            graph.replay()
            return
        b = copy(batch)
        b.ids, b.accepted = shifted, None
        # A full-width write uses exactly the same positions as verification.
        # A rejected column cannot become visible: the next target starts
        # at the first rejected input and refreshes it before MTP can read it.
        self.predict_step(hidden, b, None, kv_prefill=True)

    def propose(
        self,
        hidden,
        shifted,
        rows,
        starts,
        counts,
        *,
        prime_only=False,
        prefill=False,
        packed_history=None,
        verified_batch=None,
    ):
        if (
            prefill
            and not prime_only
            and packed_history is None
            and verified_batch is None
            and len(rows) == 1
            and starts[0] == 0
            and counts[0] == shifted.size(1)
        ):
            graph = self.graphs.get(("prime", *shifted.shape))
            if graph is not None:
                return graph.replay(self.layout, rows[0], hidden, shifted)
        if packed_history is not None:
            self._prime_packed_history(*packed_history)
        # Overwrite speculative KV from the previous step with verified target features.
        # A row accepting m tokens reads position m-1. Later draft columns are invisible.
        if verified_batch is None:
            b = Batch(self.layout, shifted, rows, starts)
        else:
            # The first MTP launch revisits exactly the target's positions.
            # Reuse its RoPE, block table and offsets without changing the
            # target graph inputs. The predictor contains no GDN layers.
            b = copy(verified_batch)
            b.ids = shifted
            b.accepted = None
        graph = self.graphs.get(("draft", *shifted.shape))
        kv_prefill = prefill and self.mtp_kv is not None
        use_graph = graph is not None and not prime_only and not kv_prefill
        if use_graph and getattr(graph, "inputs", None) is not None:
            return graph.replay(b, hidden, counts=counts)
        last = None if prime_only else torch.tensor(counts, device=self.device) - 1
        if use_graph:
            return graph.replay(b, hidden, last, counts)
        tail = self.mtp_tail and not prefill and shifted.size(1) > 1 and not prime_only
        h, ids = self.predict_step(
            hidden, b, last, kv_prefill=kv_prefill, tail_counts=counts if tail else None
        )
        if prime_only:
            return None
        draft = [ids]
        offsets = [s + n for s, n in zip(starts, counts)]
        if prefill:
            graph = self.graphs.get(("prefill_draft", len(rows), self.mtp_steps))
            if graph is not None:
                # The real first step has already primed all shifted history.
                # Stage only the next draft query. The graph builds its own
                # RoPE positions and physical KV addresses for each live row.
                query = copy(b)
                query.ids, query.starts = ids, offsets
                query.lengths = [s + 1 for s in offsets]
                suffix = graph.replay(query, h, counts=[1] * len(rows))
                return torch.cat((ids, suffix), 1)
        for i in range(1, self.mtp_steps):
            b = Batch(self.layout, ids, rows, [s + i - 1 for s in offsets])
            h, ids = self.predict_step(h, b, last, draft_step=0 if prefill else i)
            draft.append(ids)
        return torch.cat(draft, 1)


def verify(proposals, predictions, packet=None):
    """Copy one small packet. Accept only the contiguous matching prefix."""
    if packet is None:
        packet = torch.stack((predictions, proposals))
    targets, drafts = packet.tolist()
    counts = [
        next((i + 1 for i, (a, b) in enumerate(zip(out, draft[1:])) if a != b), len(out))
        for out, draft in zip(targets, drafts)
    ]
    return targets, counts


def use_dspark(route, counts):
    """All ranks use the current verified lengths, before GDN bank encoding.

    A positive threshold tests mean progress, capped to one narrow packet
    per row. A negative threshold tests if all rows made little progress.
    """
    if route < 0:
        return max(counts) <= -route
    return sum(min(n, 8) for n in counts) >= route * len(counts)


class Runner:
    """One outstanding proposal per live slot. All TP ranks execute identical steps."""

    def __init__(self, model):
        self.model = model
        self.pending = torch.empty(
            (model.layout.slots, 1 + model.draft), device=model.device, dtype=torch.long
        )
        self.counts = [1] * model.layout.slots
        self.positions = [0] * model.layout.slots
        self.lookup = Lookup(model.layout.slots, model.draft) if model.lookup else None
        self.proposal_steps = getattr(model, "proposal_steps", getattr(model, "mtp_steps", 0))
        self.direct_pending = [False] * model.layout.slots
        self.row_replaced = [False] * model.layout.slots
        self.mid_previous = [0] * model.layout.slots
        self.mid_packet = None
        self.last_skipped = False
        self.history_streak = [0] * model.layout.slots
        self.decode_budget = None
        self.padding = (
            self.pending.new_zeros((model.layout.slots, model.draft - self.proposal_steps))
            if model.expand
            else None
        )

    def _read_pending(self, rows):
        # A single D2H copy for an actual decode command. Even cancelled
        # rows may have pending guesses, so never query an inactive slot.
        start = rows[0]
        if all(row == start + i for i, row in enumerate(rows)):
            return self.pending[start : start + len(rows)].tolist()
        return self.pending.index_select(0, self.pending.new_tensor(rows)).tolist()

    def _mid_tails(self, rows):
        # The leader reuses its vote for this same dispatch. Followers need
        # to fetch the globally agreed MTP guesses only for a 16-wide graph.
        if self.mid_packet is not None and self.mid_packet[0] == tuple(rows):
            return self.mid_packet[1]
        m = self.model
        tails = {}
        for row, packet in zip(rows, self._read_pending(rows), strict=True):
            if not self.direct_pending[row] and self.mid_previous[row] >= m.mid_after:
                tails[row] = self.lookup.lead_tail(row, packet, self.proposal_steps, m.mid_min, 8)
        self.mid_packet = tuple(rows), tails
        return tails

    def _mid_width(self, rows, threshold):
        m = self.model
        # Only a committed match can justify a second 16-column GDN window.
        # Weaker evidence gets one window, preserving all seven MTP guesses.
        strong = {
            row
            for row in rows
            if self.direct_pending[row] or self.lookup.matches(row, m.row_lookup or m.direct or 8)
        }
        if len(strong) >= threshold:
            return 32
        eligible = [
            row for row in rows if row not in strong and self.mid_previous[row] >= m.mid_after
        ]
        needed = threshold - len(strong)
        if len(eligible) >= needed:
            tails = self._mid_tails(rows)
            if sum(bool(tails[row]) for row in eligible) >= needed:
                return 16
        return 8

    def _streak_width(self, rows, threshold, widths):
        # A full-batch history match still merits one wide verification
        # unless every request already fits in the narrow packet.
        narrow, wide = widths
        hits = [
            r
            for r in rows
            if self.direct_pending[r] or self.lookup.matches(r, self.model.row_lookup)
        ]
        if len(hits) < threshold:
            return narrow
        remaining = self.decode_budget
        if len(hits) == len(rows):
            if remaining is not None and all(remaining[r] <= narrow for r in rows):
                return narrow
            return wide

        # A mixed batch pays for padding every nonmatching row. Give a
        # fresh match half a vote until a real verified copy succeeds.
        # The scheduler supplies only the current output limit. Guesses
        # beyond that limit cannot contribute to the expansion vote.
        extra = wide - narrow
        needed = 2 * extra * threshold
        for row in hits:
            usable = extra
            if remaining is not None:
                usable = max(0, min(extra, remaining[row] - narrow))
            proven = self.history_streak[row] >= self.model.lookup_streak
            needed -= usable * (2 if proven else 1)
            if needed <= 0:
                return wide
        return narrow

    def decode_width(self, rows):
        widths = self.model.decode_widths(len(rows))
        if len(widths) > 1:
            threshold = max(1, (len(rows) * self.model.expand_percent + 99) // 100)
            if self.model.mid_min:
                return self._mid_width(rows, threshold)
            if self.model.lookup_streak:
                return self._streak_width(rows, threshold, widths)
            matches = 0
            for row in rows:
                if self.model.row_lookup:
                    # Use the stronger committed match for expansion. Explicit
                    # direct packets and optional staged tails also get a vote.
                    hit = (
                        self.direct_pending[row]
                        or self.lookup.matches(row, self.model.row_lookup)
                        or bool(self.lookup.post[row])
                    )
                else:
                    hit = self.lookup.repeated(row)
                if hit:
                    matches += 1
                    if matches >= threshold:
                        return widths[1]
        return widths[0]

    def _stage_post(self, rows, pending):
        # Read one contiguous packet per batch, including graph-chain replay.
        # All ranks see the same global MTP IDs. Rank zero still broadcasts
        # the width, which can narrow immediately on a change in admissions.
        self.lookup.stage_post(rows, pending.tolist(), self.proposal_steps, self.model.post_lead)

    def _extend(self, rows, width):
        # The active batch is known only now. A new admission can shrink
        # verification immediately after a prior full-width acceptance.
        steps = self.proposal_steps
        middle = self._mid_tails(rows) if self.model.mid_min and width == 16 else None
        self.mid_packet = None
        for row in rows:
            self.row_replaced[row] = False
            if self.direct_pending[row]:
                # A new admission can narrow a direct packet. Never treat a
                # cached direct position as an MTP lead or replace its tail.
                self.lookup.leads[row] = 0
                self.lookup.lengths[row] = width - 1
                continue
            if self.model.row_lookup:
                # A mixed batch already paid for MTP. Replace only this
                # slot's guesses after staging the graph-owned packet into
                # pending. Keep column zero and other slots unchanged.
                proposal = self.lookup.row_proposal(row, self.model.row_lookup, width - 1)
                if proposal:
                    self.pending[row, 1:width].copy_(self.pending.new_tensor(proposal))
                    self.row_replaced[row] = True
                    self.lookup.leads[row] = 0
                    self.lookup.lengths[row] = width - 1
                    continue
            if middle is not None:
                tail = middle.get(row, [])
            else:
                tail = self.lookup.tail(row, steps) if width > steps + 1 else []
            self.lookup.leads[row] = steps
            self.lookup.lengths[row] = steps + len(tail)
            if tail:
                self.pending[row, steps + 1 : width].copy_(self.pending.new_tensor(tail))

    def _lookup_packet(self, rows, output, counts, drafts):
        lead = drafts.tolist() if drafts is not None else None
        packets = self.lookup.propose(rows, output, counts, lead)
        return torch.tensor(packets, device=self.model.device, dtype=torch.long)

    @torch.inference_mode()
    def prefill(self, rows, ids, starts, next_ids=None, *, lengths=None):
        m = self.model
        self.mid_packet = None
        if lengths is not None and (next_ids is not None or (m.mtp_steps and m.mtp_kv is None)):
            raise ValueError("Packed prefill requires final chunks and KV-only MTP prefill")
        plan = getattr(m, "rs_plan", None)
        if plan is not None and plan.matches(m, ids, rows, starts, next_ids, lengths):
            # Per-call annotations (e.g. final-layer selection) must not persist.
            b = copy(plan.template)
        else:
            plan = None
            b = Batch(m.layout, ids, rows, starts, prefill=True, lengths=lengths)
        if self.lookup:
            # Keep each row's history private, including on follower ranks.
            # next_ids is only lookahead and belongs to the following chunk.
            chunks = ids.tolist()
            if b.sizes is not None:
                flat = chunks[0]
                chunks = [flat[end - n : end] for n, end in zip(b.sizes, b.cumulative, strict=True)]
            self.lookup.prefill(rows, starts, chunks)
        if plan is not None:
            plan.stage(b, rows[0], ids)
        graph = None
        if lengths is None and next_ids is None and len(rows) == 1 and starts[0] == 0:
            graph = m.graphs.get(("short", 1, ids.size(1)))
        if getattr(m, "rs_last", False) and graph is None:
            from .rs_last import mark

            mark(m, b, next_ids)
        h = m.forward(b) if graph is None else graph.replay(b)
        for i, row in enumerate(rows):
            self.positions[row] = b.lengths[i]
            self.mid_previous[row] = 0
            self.history_streak[row] = 0
            self.counts[row] = 1
            self.direct_pending[row] = False
            self.row_replaced[row] = False
        if lengths is not None:
            last = torch.tensor(
                [end - 1 for end in b.cumulative], device=m.device, dtype=torch.long
            )
            tail = h[0].index_select(0, last).unsqueeze(1)
            token = m.top1(tail)
        elif next_ids is None:
            token = m.top1(h[:, -1:])
        else:
            token = next_ids
        drafts = None
        if m.mtp_steps and lengths is not None:
            drafts = m.propose(
                tail,
                token,
                rows,
                [end - 1 for end in b.lengths],
                [1] * len(rows),
                prefill=True,
                packed_history=(h, b),
            )
        elif m.mtp_steps:
            shifted = torch.cat((ids[:, 1:], token), 1)
            drafts = m.propose(
                h,
                shifted,
                rows,
                starts,
                [ids.size(1)] * len(rows),
                prime_only=next_ids is not None,
                prefill=True,
            )
        if next_ids is not None:
            return None
        if getattr(m, "dspark", None) is not None and not getattr(m, "spark_route", 0):
            drafts = m.dspark.propose(rows, b.lengths, token, lead=drafts)
        if m.expand:
            output = token.tolist()
            self.lookup.commit(rows, output, [1] * len(rows))
            pending = torch.cat((token, drafts, self.padding[: len(rows)]), 1)
            if m.post_lead and len(rows) <= m.expand_batch:
                self._stage_post(rows, pending)
            self.pending.index_copy_(0, b.slots, pending)
            return output
        if self.lookup:
            output = token.tolist()
            pending = self._lookup_packet(rows, output, [1] * len(rows), drafts)
            self.pending.index_copy_(0, b.slots, pending)
            return output
        pending = torch.cat((token, drafts), 1) if drafts is not None else token
        self.pending.index_copy_(0, b.slots, pending)
        return token.tolist()

    @torch.inference_mode()
    def decode(self, rows, *, width=None):
        m = self.model
        starts = [self.positions[i] for i in rows]
        if m.expand:
            if width is None:
                width = self.decode_width(rows)
            elif width not in m.decode_widths(len(rows)):
                raise ValueError("Invalid verification width for active batch")
            self._extend(rows, width)
        else:
            width = self.pending.size(1)
        self.last_width = width
        graph = m.graphs.get(("target", len(rows), width))
        inputs = getattr(graph, "inputs", None)
        if inputs is not None:
            b = inputs.stage(self.pending, rows, starts, [self.counts[i] for i in rows])
            idx, ids = b.slots, b.ids
        else:
            idx = torch.tensor(rows, device=m.device)
            ids = self.pending.index_select(0, idx)[:, :width].contiguous()
            accepted = (
                torch.tensor([self.counts[i] for i in rows], device=m.device, dtype=torch.int32)
                if m.draft
                else None
            )
            b = Batch(m.layout, ids, rows, starts, accepted)
        if graph is None:
            hidden = m.forward(b)
            predicted = m.top1(hidden)
        else:
            hidden, predicted = graph.replay(b)
        if m.draft:
            early = m.graphs.get(("early", len(rows), width))
            if early is not None and (graph is not early.target or b is not graph.b):
                early = None
            packet = early.begin() if early is not None else getattr(graph, "verification", None)
            output, counts = verify(ids, predicted, packet)
            if self.lookup:
                # A padding zero may match a real target zero. Accept no more
                # than the true proposed prefix plus one target correction.
                counts = [min(n, self.lookup.lengths[row] + 1) for n, row in zip(counts, rows)]
            direct = None
            spark = getattr(m, "dspark", None)
            static_direct = spark is not None and not m.expand and bool(m.direct)
            if m.expand or static_direct:
                # TP top1 has already gathered the same target IDs on every
                # rank. Use only the verified prefix, never local device data,
                # clocks or future admissions, to choose a collective path.
                self.lookup.commit(rows, output, counts)
                if m.direct:
                    # A fully verified, non-padded wide packet qualifies
                    # only after the target correction has been committed.
                    if not m.direct_full or min(counts) == m.draft + 1:
                        direct = self.lookup.direct(rows, m.direct)
                    self.last_skipped = direct is not None
                    for row in rows:
                        self.direct_pending[row] = self.last_skipped
                        if static_direct and self.last_skipped:
                            self.lookup.leads[row] = 0
                            self.lookup.lengths[row] = m.draft
            drafts = None
            route = getattr(m, "spark_route", 0)
            parallel = (
                spark is not None and direct is None and (not route or use_dspark(route, counts))
            )
            use_mtp = bool(m.mtp_steps) and direct is None and not (parallel and route)
            if use_mtp:
                if early is not None:
                    drafts = early.draft.replay(b, counts=counts)
                else:
                    drafts = m.propose(hidden, predicted, rows, starts, counts, verified_batch=b)
            elif m.mtp_steps and early is None:
                # A later step may return to the autoregressive path. Write
                # the verified hidden/next-token pairs even when skipping it now.
                m.refresh(hidden, predicted, b, graph)
            if parallel:
                # verify() already returned the globally agreed IDs. An
                # accepted prefix includes its final target correction.
                last = self.pending.new_tensor(
                    [[tokens[n - 1]] for tokens, n in zip(output, counts, strict=True)]
                )
                ends = [s + n for s, n in zip(starts, counts, strict=True)]
                drafts = spark.propose(rows, ends, last, lead=drafts)
            if direct is not None:
                pending = self.pending.new_tensor(direct)
            elif static_direct:
                # A mixed batch missed the all-row shortcut. Its verified
                # history is already committed, so only build the next guesses.
                packets = self.lookup.propose_committed(
                    rows, output, counts, drafts.tolist(), prefer_history=m.direct
                )
                pending = self.pending.new_tensor(packets)
            elif self.lookup and not m.expand:
                pending = self._lookup_packet(rows, output, counts, drafts)
            else:
                draft_graph = (
                    early.draft if early is not None else m.graphs.get(("draft", *ids.shape))
                )
                pending = getattr(draft_graph, "next_packet", None) if not parallel else None
                if pending is None and not parallel:
                    end = (
                        draft_graph.last
                        if getattr(draft_graph, "inputs", None) is not None
                        else torch.tensor(counts, device=m.device) - 1
                    )
                    last = predicted.gather(1, end[:, None])
                if pending is None:
                    parts = (last, drafts)
                    if m.expand:
                        parts += (self.padding[: len(rows)],)
                    pending = torch.cat(parts, 1)
                if m.post_lead and len(rows) <= m.expand_batch:
                    self._stage_post(rows, pending)
        else:
            counts = [1] * len(rows)
            output = predicted.tolist()
            pending = predicted
        if getattr(graph, "verification", None) is not None and rows == list(range(len(rows))):
            self.pending[: len(rows)].copy_(pending)
        else:
            self.pending.index_copy_(0, idx, pending)
        for row, n in zip(rows, counts):
            self.positions[row] += n
            if m.lookup_streak:
                # Count only completely accepted history packets. Never
                # credit the extra target token, a partial hit, or an MTP
                # guess. This must precede the GDN bank encoding below.
                if n == width and not self.lookup.leads[row]:
                    self.history_streak[row] += n - 1
                else:
                    self.history_streak[row] = 0
            if m.mid_min:
                # A successful prefix of n predictions contains n-1 drafts.
                # The GDN cursor below is bank-encoded, never a success count.
                self.mid_previous[row] = n - 1
            if m.draft == 31:
                # The old physical half containing the accepted state becomes
                # the beginning of this iteration's logical page table.
                n = 1 + ((n - 1) ^ ((self.counts[row] - 1) & 16))
            self.counts[row] = n
        return [p[:n] for p, n in zip(output, counts)]

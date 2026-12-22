"""Tensor-parallel text decoder and one-layer Qwen multi-token proposer."""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .attention import RMS, Attention, Batch, Delta, Layout
from .linear import swiglu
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

    def __call__(self, x):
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
    ):
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.tp = dist.get_world_size() if dist.is_initialized() else 1
        w = Weights(path, device, dtype, self.rank, self.tp, nz)
        self.cfg = c = w.cfg
        self.device = w.device
        self.max_length = max_length
        if not 0 < max_length <= c.max_position_embeddings or slots < 1:
            raise ValueError("Invalid context or slot count")
        if not 0 <= draft <= 16 or (
            draft
            and (
                c.q4
                or "mtp.fc.weight" not in w.names
                or getattr(c, "mtp_use_dedicated_embeddings", False)
            )
        ):
            raise ValueError("MTP needs Qwen3.5-compatible shared embeddings and mtp.* weights")
        self.layout = Layout(w, slots, max_length, draft, gdn_backend, ssm_dtype, kv_tokens)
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
        self.draft_head = self.head.proposal_head(nz=nz) if draft else None
        self.draft = draft
        self.graphs = {}
        self.mtp_kv = None
        if draft:
            self.h_norm = RMS(w, "mtp.pre_fc_norm_hidden")
            self.e_norm = RMS(w, "mtp.pre_fc_norm_embedding")
            self.fc = w.project(("mtp.fc",))
            self.predictor = Layer(w, "mtp.layers.0.", "full_attention", self.layout)
            self.mtp_norm = RMS(w, "mtp.norm")
            if mtp_prefill_kv is None:
                mtp_prefill_kv = os.getenv("QWEN_MTP_PREFILL_KV", "0") == "1"
            if mtp_prefill_kv:
                # Repack once. Slicing the packed QKV matrix would break NZ layout.
                p = "mtp.layers.0.self_attn."
                self.mtp_kv = w.project(
                    (p + "k_proj", 0, None, True), (p + "v_proj", 0, None, True)
                )

    def forward(self, b):
        x = F.embedding(b.ids, self.embed)
        if self.cfg.q4:
            x = x.repeat(1, 1, self.cfg.hc_count)
        for layer in self.layers:
            x = layer(x, b)
        return self.norm(x)

    def top1(self, h, *, proposal=False):
        # Target prefill, verification and target graphs always use self.head.
        head = self.draft_head if proposal else self.head
        values, ids = head(h).max(-1)
        if self.tp == 1:
            return ids
        # Transfer two scalars per position per rank instead of the full vocabulary.
        pair = torch.stack((values.float(), ids.float()), -1).reshape(-1, 2)
        full = pair.new_empty(self.tp * pair.size(0), 2)
        dist.all_gather_into_tensor(full, pair)
        scores, tokens = full.view(self.tp, -1, 2).unbind(-1)
        ranks = scores.argmax(0, keepdim=True)
        winner = tokens.gather(0, ranks).long() + ranks * (self.cfg.vocab_size // self.tp)
        return winner.reshape(ids.shape)

    def predict_step(self, h, b, last, *, kv_prefill=False):
        x = self.fc(torch.cat((self.e_norm(F.embedding(b.ids, self.embed)), self.h_norm(h)), -1))
        if kv_prefill:
            # A single-layer MTP reads earlier tokens only through its KV cache.
            # Preserve the full FC shape and exactly the same shifted embeddings.
            n = b.ids.size(1) - int(last is not None)
            if n:
                prefix = b if last is None else Batch(self.layout, b.ids[:, :n], b.rows, b.starts)
                kv = self.mtp_kv(self.predictor.pre(x[:, :n]))
                self.predictor.attn.write_kv(*kv.chunk(2, -1), prefix)
            if last is None:
                return None, None
            if n:
                b = Batch(self.layout, b.ids[:, -1:], b.rows, [end - 1 for end in b.lengths])
                x = x[:, -1:].contiguous()
        y = self.predictor(x, b)
        if last is None:
            return None, None
        if b.ids.size(1) > 1:
            y = y.gather(1, last[:, None, None].expand(-1, 1, y.size(-1)))
        y = self.mtp_norm(y)
        return y, self.top1(y, proposal=True)

    def propose(self, hidden, shifted, rows, starts, counts, *, prime_only=False, prefill=False):
        # Overwrite speculative KV from the previous step with verified target features.
        # A row accepting m tokens reads position m-1. Later draft columns are invisible.
        b = Batch(self.layout, shifted, rows, starts)
        last = None if prime_only else torch.tensor(counts, device=self.device) - 1
        graph = self.graphs.get(("draft", *shifted.shape))
        kv_prefill = prefill and self.mtp_kv is not None
        if graph is not None and not prime_only and not kv_prefill:
            return graph.replay(b, hidden, last, counts)
        h, ids = self.predict_step(hidden, b, last, kv_prefill=kv_prefill)
        if prime_only:
            return None
        draft = [ids]
        offsets = [s + n for s, n in zip(starts, counts)]
        for i in range(1, self.draft):
            b = Batch(self.layout, ids, rows, [s + i - 1 for s in offsets])
            h, ids = self.predict_step(h, b, last)
            draft.append(ids)
        return torch.cat(draft, 1)


def verify(proposals, predictions):
    """Copy one small packet. Accept only the contiguous matching prefix."""
    targets, drafts = torch.stack((predictions, proposals)).tolist()
    counts = [
        next((i + 1 for i, (a, b) in enumerate(zip(out, draft[1:])) if a != b), len(out))
        for out, draft in zip(targets, drafts)
    ]
    return targets, counts


class Runner:
    """One outstanding proposal per live slot. All TP ranks execute identical steps."""

    def __init__(self, model):
        self.model = model
        self.pending = torch.empty(
            (model.layout.slots, 1 + model.draft), device=model.device, dtype=torch.long
        )
        self.counts = [1] * model.layout.slots
        self.positions = [0] * model.layout.slots

    @torch.inference_mode()
    def prefill(self, rows, ids, starts, next_ids=None):
        m = self.model
        b = Batch(m.layout, ids, rows, starts)
        h = m.forward(b)
        for i, row in enumerate(rows):
            self.positions[row] = b.lengths[i]
            self.counts[row] = 1
        if next_ids is None:
            token = m.top1(h[:, -1:])
        else:
            token = next_ids
        pending = token
        if m.draft:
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
            if drafts is not None:
                pending = torch.cat((token, drafts), 1)
        if next_ids is not None:
            return None
        self.pending.index_copy_(0, b.slots, pending)
        return token.tolist()

    @torch.inference_mode()
    def decode(self, rows):
        m = self.model
        idx = torch.tensor(rows, device=m.device)
        ids = self.pending.index_select(0, idx)
        starts = [self.positions[i] for i in rows]
        accepted = (
            torch.tensor([self.counts[i] for i in rows], device=m.device, dtype=torch.int32)
            if m.draft
            else None
        )
        b = Batch(m.layout, ids, rows, starts, accepted)
        graph = m.graphs.get(("target", *ids.shape))
        if graph is None:
            hidden = m.forward(b)
            predicted = m.top1(hidden)
        else:
            hidden, predicted = graph.replay(b)
        if m.draft:
            output, counts = verify(ids, predicted)
            # Predicted positions preceding the first mismatch equal the proposals.
            drafts = m.propose(hidden, predicted, rows, starts, counts)
            last = predicted.gather(1, torch.tensor(counts, device=m.device)[:, None] - 1)
            pending = torch.cat((last, drafts), 1)
        else:
            counts = [1] * len(rows)
            output = predicted.tolist()
            pending = predicted
        self.pending.index_copy_(0, idx, pending)
        for row, n in zip(rows, counts):
            self.positions[row] += n
            self.counts[row] = n
        return [p[:n] for p, n in zip(output, counts)]

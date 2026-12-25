"""Qwen3 DSpark greedy block proposals, sharing the target's page allocation only."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from .attention import Batch
from .draft_window import DraftWindow
from .graphs import DecodeGraph, DecodeInputs
from .linear import swiglu


def _rms(x, weight, eps):
    if x.device.type == "npu":
        import torch_npu

        return torch_npu.npu_rms_norm(x.contiguous(), weight, epsilon=eps)[0]
    return F.rms_norm(x, (x.size(-1),), weight, eps)


def _rope(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def _store(cache, k, v, offsets):
    if k.device.type == "npu":
        import torch_npu

        torch_npu.npu_scatter_pa_kv_cache(
            key=k.contiguous(),
            value=v.contiguous(),
            key_cache=cache[0],
            value_cache=cache[1],
            slot_mapping=offsets,
            cache_mode="Norm",
        )
    else:
        for dst, src in zip(cache, (k, v), strict=True):
            dst.flatten(0, 1).index_copy_(0, offsets, src)


class DSpark:
    def __init__(self, target, path):
        root = Path(path)
        c = json.loads((root / "config.json").read_bytes())
        spec = c["dflash_config"]
        self.layout = layout = target.layout
        self.embed = target.embed
        self.width = getattr(target, "proposal_steps", target.draft)
        self.lead = 0 if getattr(target, "spark_route", 0) else target.mtp_steps
        self.taps = tuple(spec["target_layer_ids"])
        tokens = int(os.getenv("QWEN_DSPARK_WINDOW", "0"))
        self.window = DraftWindow(layout, tokens) if tokens else None
        self.compact = os.getenv("QWEN_DSPARK_COMPACT", "0") == "1" and self.window is not None
        self.mask = spec["mask_token_id"]
        self.tp = target.tp
        self.d = c["head_dim"]
        self.eps = c["rms_norm_eps"]
        h = c["hidden_size"]
        v = c["draft_vocab_size"]
        n = c["num_hidden_layers"]
        if (
            c.get("architectures") != ["Qwen3DSparkModel"]
            or spec.get("projector_type") != "dspark"
            or spec.get("attention_mode") != "gqa"
            or c.get("markov_head_type") != "vanilla"
            or not c.get("sample_from_anchor", True)
            or c.get("is_causal")
            or spec.get("causal")
            or c.get("sliding_window")
            or c.get("layer_types") != ["full_attention"] * n
            or c.get("attention_bias")
            or c["hidden_act"] != "silu"
            or not 1 <= self.width <= min(16, c["block_size"])
            or not self.taps
            or tuple(sorted(set(self.taps))) != self.taps
            or min(self.taps) < 0
            or max(self.taps) >= len(target.layers)
            or c["num_target_layers"] != len(target.layers)
            or h != target.cfg.hidden_size
            or c["vocab_size"] != target.cfg.vocab_size
            or not 0 <= self.mask < c["vocab_size"]
            or c["max_position_embeddings"] < target.max_length
            or c["rope_parameters"]["rope_type"] != "default"
            or self.d % 2
            or c["num_attention_heads"] % c["num_key_value_heads"]
            or any(x % self.tp for x in (c["num_key_value_heads"], c["intermediate_size"], v))
        ):
            raise ValueError("Incompatible Qwen3 DSpark checkpoint, target, TP or block width")
        self.qh = c["num_attention_heads"] // self.tp
        self.kh = c["num_key_value_heads"] // self.tp
        self.graphs = {}
        self.layers = []
        rank = target.rank
        device, dtype = self.embed.device, self.embed.dtype
        theta = c["rope_parameters"]["rope_theta"]
        freq = theta ** (-torch.arange(0, self.d, 2, device=device, dtype=torch.float32) / self.d)
        angles = (layout.steps.float()[:, None] * freq).repeat(1, 2)
        self.cos, self.sin = angles.cos().to(dtype), angles.sin().to(dtype)
        q, kv, mlp = self.qh * self.d, self.kh * self.d, c["intermediate_size"] // self.tp
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as f:

            def weight(key, shape, axis=None):
                slab = f.get_slice(key + ".weight")
                expected = list(shape)
                if axis is not None:
                    expected[axis] *= self.tp
                if slab.get_shape() != expected:
                    raise ValueError(f"Unexpected DSpark weight shape for {key}")
                if axis is None:
                    t = slab[:]
                else:
                    width = shape[axis]
                    part = slice(rank * width, (rank + 1) * width)
                    t = slab[part] if axis == 0 else slab[:, part]
                return t.contiguous().to(device=device, dtype=dtype)

            delta = f.get_tensor("d2t")
            ids = torch.arange(v) + delta
            if (
                delta.shape != (v,)
                or delta.dtype != torch.long
                or ids.unique().numel() != v
                or ids.min() < 0
                or ids.max() >= c["vocab_size"]
            ):
                raise ValueError("Invalid DSpark d2t offsets")
            self.ids = ids.to(device)
            self.fc = weight("fc", (h, len(self.taps) * h))
            self.norm = weight("norm", (h,))
            self.ctx_norm = weight("hidden_norm", (h,))
            r = c["markov_rank"]
            self.w1 = weight("markov_head.markov_w1", (c["vocab_size"], r))
            self.w2 = weight("markov_head.markov_w2", (v, r))
            # Replicate the small transition head. A single gather of base
            # logits avoids a collective at every sequential Markov step.
            if "lm_head.weight" in set(f.keys()):
                self.head = weight("lm_head", (v // self.tp, h), 0)
            else:
                raise ValueError("DSpark needs a reduced lm_head from the matching target")
            context = []
            for i in range(n):
                p = f"layers.{i}."
                a = p + "self_attn."
                m = p + "mlp."
                k = weight(a + "k_proj", (kv, h), 0)
                value = weight(a + "v_proj", (kv, h), 0)
                context.extend((k, value))
                self.layers.append(
                    SimpleNamespace(
                        pre=weight(p + "input_layernorm", (h,)),
                        post=weight(p + "post_attention_layernorm", (h,)),
                        qkv=torch.cat((weight(a + "q_proj", (q, h), 0), k, value)),
                        qnorm=weight(a + "q_norm", (self.d,)),
                        knorm=weight(a + "k_norm", (self.d,)),
                        out=weight(a + "o_proj", (h, q), 1),
                        gate_up=torch.cat(
                            [weight(m + x + "_proj", (mlp, h), 0) for x in ("gate", "up")]
                        ),
                        down=weight(m + "down_proj", (h, mlp), 1),
                        cache=tuple(
                            self.embed.new_zeros(layout.num_blocks, layout.block, self.kh, self.d)
                            for _ in range(2)
                        ),
                    )
                )
            self.context = torch.cat(context)
        self.boundaries = {
            target.layers[i + 1].pre for i in self.taps if i + 1 < len(target.layers)
        }

        self.ops = None
        if os.getenv("QWEN_DSPARK_FUSED") == "1":
            if (
                device.type != "npu"
                or dtype != torch.bfloat16
                or target.p2p is None
                or (self.tp, h, n, self.d, self.qh, self.kh, v, r)
                != (4, 5120, 5, 128, 8, 2, 64000, 256)
                or layout.slots > 32
                or layout.slots * self.width > 160
            ):
                raise ValueError("Fused DSpark requires the TP4 BF16 27B draft and a P2P ring")
            import infer_ops
            import torch_npu

            self.ops = infer_ops
            self.ring = target.p2p
            self.offset = rank * (v // self.tp)
            self.delta = delta.to(device)
            # Separate flags for Markov's seven dependent winner reductions.
            self.ipc = infer_ops.alloc_shmem_uint8((self.tp - 1) * 4096, device.index)
            self.gen = torch.zeros(8, dtype=torch.long, device=device)
            infer_ops.shmem_barrier_all()
            self.w2 = self.w2.narrow(0, self.offset, v // self.tp).clone()
            self.rope = torch.cat((self.cos[:, :64], self.sin[:, :64]), -1)
            self.keys = torch.stack([layer.knorm for layer in self.layers])
            # Pack only the proposal model. Its logits never select output IDs.
            for obj, names in [(self, ("fc", "context", "head"))] + [
                (layer, ("qkv", "out", "gate_up", "down")) for layer in self.layers
            ]:
                for name in names:
                    setattr(obj, name, torch_npu.npu_format_cast(getattr(obj, name), 29))

    def _angles(self, positions):
        return tuple(
            t.index_select(0, positions.flatten())[:, None, :] for t in (self.cos, self.sin)
        )

    def project(self, states):
        if len(states) != len(self.taps):
            raise RuntimeError("DSpark target hidden-state capture is incomplete")
        return F.linear(torch.cat(states, -1), self.fc)

    def write_context(self, states, b):
        # Even rejected columns may be computed here. They lie past the
        # committed end and the next query overwrites its entire visible tail.
        projected = getattr(b, "ds_context", None)
        hidden = [x.flatten(0, 1) for x in states]
        if isinstance(projected, tuple):
            segments, x = projected

            # Keep absolute positions and physical page offsets. The shortened
            # row order is private to the draft projection and KV scatter.
            def select(t):
                return torch.cat([t[i:j] for i, j in segments])

            view = SimpleNamespace(
                positions=select(b.positions.flatten()), offsets=select(b.offsets)
            )
            self._write_span(view, hidden, x, 0, len(x))
            return
        segments = [(0, b.ids.numel())]
        if self.window is not None and b.prefill and b.sizes is None and len(b.rows) == 1:
            segments = self.window.history_segments(b.starts, b.ids.numel())
        elif self.compact and b.prefill and b.sizes is not None:
            segments = self.window.packed_segments(b.starts, b.sizes)
        for left, right in segments:
            self._write_span(b, hidden, projected, left, right)

    def _write_span(self, b, hidden, projected, left, right):
        for start in range(left, right, 2048):
            span = slice(start, min(start + 2048, right))
            x = self.project([h[span] for h in hidden]) if projected is None else projected[span]
            kv = F.linear(_rms(x, self.ctx_norm, self.eps), self.context)
            if self.ops is not None:
                keys, values = self.ops.dspark_context_kv_norm_rope(
                    kv,
                    self.keys,
                    self.rope,
                    b.positions.flatten()[span],
                    self.eps,
                    len(self.layers),
                    self.kh,
                )
                for i, layer in enumerate(self.layers):
                    _store(layer.cache, keys[i], values[i], b.offsets[span])
                continue
            angles = self._angles(b.positions.flatten()[span])
            parts = kv.view(len(x), len(self.layers), 2, self.kh, self.d)
            for i, layer in enumerate(self.layers):
                k = _rope(_rms(parts[:, i, 0], layer.knorm, self.eps), *angles)
                _store(layer.cache, k, parts[:, i, 1], b.offsets[span])

    def _attention(self, q, cache, b, capture):
        # DSpark's mask block is bidirectional; only target verification is causal.
        if q.device.type == "npu":
            import torch_npu

            op = capture.attention if capture else torch_npu.npu_fused_infer_attention_score
            return op(
                query=q.contiguous(),
                key=cache[0].flatten(2),
                value=cache[1].flatten(2),
                block_table=b.block_table,
                block_size=self.layout.block,
                input_layout="TND",
                actual_seq_lengths=b.cumulative,
                actual_seq_lengths_kv=b.lengths,
                atten_mask=None,
                sparse_mode=0,
                num_heads=self.qh,
                num_key_value_heads=self.kh,
                scale=self.d**-0.5,
            )[0]
        out = []
        for i, length in enumerate(b.lengths):
            pages = b.block_table[i, : (length + self.layout.block - 1) // self.layout.block].long()
            k, v = [
                x.index_select(0, pages)
                .flatten(0, 1)[:length]
                .transpose(0, 1)
                .repeat_interleave(self.qh // self.kh, 0)
                for x in cache
            ]
            query = q[i * self.width : (i + 1) * self.width].transpose(0, 1)
            out.append(F.scaled_dot_product_attention(query, k, v).transpose(0, 1))
        return torch.cat(out)

    def _sample(self, x, anchor):
        local = F.linear(x, self.head)
        steps = self.width - self.lead
        if self.ops is not None:
            return self.ops.dspark_markov_decode(
                local.view(len(anchor), steps, -1),
                anchor.flatten().contiguous(),
                self.w1,
                self.w2,
                d2t=self.delta,
                local_ipc=self.ipc,
                local_gen=self.gen,
                vocab_offset=self.offset,
                use_p2p=True,
            )
        if self.tp > 1:
            gathered = local.new_empty(self.tp * local.size(0), local.size(1))
            dist.all_gather_into_tensor(gathered, local)
            local = gathered.view(self.tp, *local.shape).permute(1, 0, 2).contiguous()
        scores = local.view(anchor.shape[0], steps, -1).float()
        prev = anchor.flatten()
        tokens = []
        for i in range(steps):
            bias = F.linear(self.w1.index_select(0, prev), self.w2).float()
            prev = self.ids.index_select(0, (scores[:, i] + bias).argmax(-1))
            tokens.append(prev)
        return torch.stack(tokens, 1)

    def _reduce(self, delta, x, weight):
        if self.ops is not None:
            # DSpark norms store gamma directly, with no Qwen target offset.
            norm = SimpleNamespace(weight=weight, eps=self.eps)
            h, residual = self.ring.reduce(delta.unsqueeze(0), x.unsqueeze(0), norm)
            return h[0], residual[0]
        if self.tp > 1:
            dist.all_reduce(delta)
        x = x + delta
        return _rms(x, weight, self.eps), x

    def _query(self, b, capture=None, lead=None):
        if self.window is not None:
            b = self.window.bind_block(b, b.positions[:, -1])
        x = F.embedding(b.ids.flatten(), self.embed)
        angles = self._angles(b.positions) if self.ops is None else None
        h = _rms(x, self.layers[0].pre, self.eps)
        for i, layer in enumerate(self.layers):
            qkv = F.linear(h, layer.qkv)
            if self.ops is not None:
                q, k, v = self.ops.dspark_split_qkv_rmsnorm_rope(
                    qkv,
                    layer.qnorm,
                    layer.knorm,
                    self.rope,
                    b.positions.flatten(),
                    self.eps,
                    self.qh,
                    self.kh,
                )
                # Some infer_ops builds return flattened head dimensions.
                q = q.view(len(x), self.qh, self.d)
                k = k.view(len(x), self.kh, self.d)
                v = v.view(len(x), self.kh, self.d)
            else:
                q, k, v = qkv.view(len(x), -1, self.d).split((self.qh, self.kh, self.kh), 1)
                q = _rope(_rms(q, layer.qnorm, self.eps), *angles)
                k = _rope(_rms(k, layer.knorm, self.eps), *angles)
            _store(layer.cache, k, v, b.offsets)
            y = F.linear(self._attention(q, layer.cache, b, capture).flatten(1), layer.out)
            h, x = self._reduce(y, x, layer.post)
            y = F.linear(swiglu(F.linear(h, layer.gate_up)), layer.down)
            following = self.layers[i + 1].pre if i + 1 < len(self.layers) else self.norm
            h, x = self._reduce(y, x, following)
        if lead is not None:
            # Preserve the trained anchor/MASK block and absolute positions.
            # The first suffix transition uses the final MTP winner, in
            # target vocabulary coordinates. No logits for the lead are needed.
            suffix = h.view(len(b.rows), self.width, -1)[:, self.lead :]
            tail = self._sample(suffix.flatten(0, 1), lead[:, -1])
            return torch.cat((lead, tail), 1)
        return self._sample(h, b.ids[:, 0])

    def propose(self, rows, ends, anchor, lead=None):
        if (self.lead and (lead is None or lead.shape != (len(rows), self.lead))) or (
            not self.lead and lead is not None
        ):
            raise ValueError("MTP lead does not match DSpark suffix")
        ids = anchor.new_full((len(rows), self.width), self.mask)
        ids[:, :1].copy_(anchor)
        graph = self.graphs.get(len(rows))
        if graph is not None:
            return graph.run(ids, rows, ends, lead)
        return self._query(Batch(self.layout, ids, rows, ends), lead=lead)


class ProposalGraph(DecodeGraph):
    """Reuse the target graph's per-FIA length updates for a noncausal block."""

    def __init__(self, draft, n, stream, update):
        ids = torch.full((n, draft.width), draft.mask, device=draft.embed.device, dtype=torch.long)
        self.b = Batch(draft.layout, ids, list(range(n)), [1] * n)
        self.tasks, self.workspace, self.update = [], {}, update
        self.inputs = DecodeInputs(draft.layout, n, draft.width, target=False)
        self.inputs.tokens.fill_(draft.mask)
        self.window = draft.window
        self.lead = ids.new_zeros((n, draft.lead)) if draft.lead else None
        draft._query(self.b, lead=self.lead)
        torch.npu.synchronize()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=stream):
            self.b = self.inputs.build(draft.layout)
            self.result = draft._query(self.b, self, self.lead)

    def run(self, ids, rows, ends, lead=None):
        # Noncausal proposal positions start at the committed length.
        if lead is not None:
            self.lead.copy_(lead)
        self.inputs.stage(ids, rows, ends, [1] * len(rows))
        return super().replay(self.b)

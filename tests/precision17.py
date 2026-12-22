"""Localize a forced-prefix divergence in the actual QwenInfer target graphs.

Use the same environment and arguments as tests.long_parity. No installation.
No raw prompt, activation, vocabulary entry or generated text is written.
"""

import argparse
import json
import os
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from qwen_engine.attention import RMS, Attention, Delta
from qwen_engine.graphs import DecodeGraph, capture
from qwen_engine.model import Model, Runner
from qwen_engine.p2p import DecodeRings
from qwen_engine.weights import Projection
from tests.long_parity import cases, single


def emit(**data):
    print(json.dumps(dict(rank=dist.get_rank(), **data)), flush=True)


def select_many(items, batch, width, row, col):
    """Keep exact original dtypes; avoid one D2H wait for each graph tensor."""
    groups = defaultdict(list)
    for name, value in items.items():
        if value.numel() % (batch * width):
            raise AssertionError((name, value.shape))
        v = value.reshape(batch, width, -1)[row, col]
        groups[v.dtype].append((name, v))
    selected = {}
    for entries in groups.values():
        arrays = [v for _, v in entries]
        chunks = [torch.cat(arrays[i : i + 48]) for i in range(0, len(arrays), 48)]
        buf = torch.cat(chunks).cpu()
        for (name, _), piece in zip(entries, buf.split([v.numel() for v in arrays]), strict=True):
            selected[name] = piece
    return {key: selected[key] for key in items}


def differences(wide, one, limit=10):
    if list(wide) != list(one):
        raise AssertionError((set(wide) - set(one), set(one) - set(wide)))
    examples, changed, first_kind = [], 0, {}
    for name, a in wide.items():
        b = one[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError((name, a.shape, b.shape, a.dtype, b.dtype))
        if torch.equal(a, b):
            continue
        changed += 1
        first_kind.setdefault(name.split(".", 1)[-1], name.split(".", 1)[0])
        if len(examples) < limit or name.startswith("head."):
            examples.append(
                [
                    name,
                    int((a != b).sum()),
                    a.numel(),
                    float((a.float() - b.float()).abs().max()),
                ]
            )
    return {"changed": changed, "first": examples, "first_layer_by_kind": first_kind}


class Taps:
    """Extend lifetimes only. No extra NPU kernels are inserted at capture."""

    def __init__(self, model, batch, width):
        self.model, self.batch, self.width = model, batch, width
        self.entries, self.names, self.modules = {}, {}, {}
        for i, layer in enumerate(model.layers):
            a, prefix = layer.attn, f"{i:02d}."
            defs = {
                layer.pre: "pre",
                layer.post: "post",
                layer.mlp.gate_up: "gate",
                layer.mlp.out: "down",
                a: "gdn" if isinstance(a, Delta) else "fia",
            }
            if isinstance(a, Delta):
                defs.update({a.proj: "qkvz", a.output: "gdn_out"})
            else:
                defs.update({a.qkv: "qkv", a.o: "attn_out"})
            for module, key in defs.items():
                self.names[id(module)] = prefix + key
                self.modules[prefix + key] = module
        self.names[id(model.norm)] = "last.norm"
        self.names[id(model.head)] = "head"

    def put(self, module, suffix, tensor):
        if self.model.layout.capture is None or id(module) not in self.names:
            return
        name = self.names[id(module)] + "." + suffix
        # from_quant and __call__ can both see the same storage.
        if module is self.model.head and getattr(self.model, "align_head", False):
            tensor = tensor[: self.batch * self.width]
        self.entries[name] = tensor

    @contextmanager
    def tracing(self):
        forward, quant = Projection.__call__, Projection.from_quant
        project, norm = Delta.project_ab, RMS.__call__
        store, fia = Attention.store_kv, Attention._ascend
        reduce, rq = DecodeRings.reduce, DecodeRings.reduce_quant

        def call(p, x):
            self.put(p, "input", x)
            y = forward(p, x)
            self.put(p, "output", y)
            return y

        def from_quant(p, q, step, dtype):
            self.put(p, "codes", q)
            self.put(p, "scale", step)
            y = quant(p, q, step, dtype)
            self.put(p, "output", y)
            return y

        def ab(a, x, batch):
            self.put(a, "ab_input", x)
            y = project(a, x, batch)
            self.put(a, "ab", y)
            return y

        def rms(r, x):
            y = norm(r, x)
            self.put(r, "output", y)
            return y

        def kv(a, k, v, b):
            self.put(a, "key", k)
            self.put(a, "value", v)
            return store(a, k, v, b)

        def attend(a, q, b, trim=None):
            if trim is not None:
                raise AssertionError("Diagnostic expects a single FIA task per layer, width <= 16")
            self.put(a, "query", q)
            y = fia(a, q, b, trim)
            self.put(a, "output", y)
            return y

        def reduced(r, delta, x, norm):
            y, res = reduce(r, delta, x, norm)
            self.put(norm, "residual", res)
            self.put(norm, "normalized", y)
            return y, res

        def reduced_quant(r, delta, x, norm, *, dual=False):
            result = rq(r, delta, x, norm, dual=dual)
            self.put(norm, "residual", result[2])
            self.put(norm, "codes", result[0])
            self.put(norm, "step", result[1])
            if dual:
                self.put(norm, "normalized", result[3])
            return result

        with ExitStack() as stack:
            for cls, method, fn in [
                (Projection, "__call__", call),
                (Projection, "from_quant", from_quant),
                (Delta, "project_ab", ab),
                (RMS, "__call__", rms),
                (Attention, "store_kv", kv),
                (Attention, "_ascend", attend),
                (DecodeRings, "reduce", reduced),
                (DecodeRings, "reduce_quant", reduced_quant),
            ]:
                stack.enter_context(patch.object(cls, method, fn))
            yield

    def snapshot(self, row, col, position, stride, prefix):
        selected = select_many(self.entries, self.batch, self.width, row, col)
        # Compare the exact published GDN checkpoint for this query. A
        # speculative output lives in column c even if later columns reject.
        # For KV compare only decode additions. No prompt KV is exported.
        base = row * (1 + self.model.draft)
        state, conv, kv = [], [], []
        for i, layer in enumerate(self.model.layers):
            a = layer.attn
            if isinstance(a, Delta):
                state.append((i, a.state[base + col].flatten()))
                taps = a.conv.size(-1) - 1
                conv.append((i, a.history[base, col : col + taps].flatten()))
            else:
                start = row * stride * 128 + prefix
                for k, t in (("key", a.k), ("value", a.v)):
                    kv.append(
                        (
                            f"{i:02d}.{k}",
                            t.flatten(0, 1)[start : start + position].flatten(),
                        )
                    )
        cache = {}
        for group, items in (("ssm", state), ("conv", conv), ("kv", kv)):
            if not items:
                continue
            packed = torch.cat([x for _, x in items]).cpu()
            chunks = packed.split([x.numel() for _, x in items])
            for (i, _), x in zip(items, chunks, strict=True):
                layer = f"{i:02d}" if isinstance(i, int) else i
                cache[layer + "." + group] = x
        return selected, cache

    def fia_check(self, graph, row, col, single_values, packet_values):
        # Independent local single-query FIA on exactly the packet's Q,
        # cache and visible prefix. No HCCL and no cache writes.
        checks = {}
        for key, module in self.modules.items():
            if not key.endswith(".fia"):
                continue
            q = self.entries[key + ".query"]
            from copy import copy

            ref_batch = copy(graph.b)
            if getattr(ref_batch, "fia_step", 0):
                ref_batch.fia_step = 0
                ref_batch.fia_table = ref_batch.decode_table(20)
            single_out = module._ascend(q[:, col : col + 1], ref_batch, trim=self.width - col - 1)
            v = single_out[row, 0].reshape(-1).cpu()
            checks[key] = [
                int((v != packet_values[key + ".output"]).sum()),
                int((v != single_values[key + ".output"]).sum()),
            ]
        return {k: v for k, v in checks.items() if any(v)}


@contextmanager
def graph_taps(model):
    init = DecodeGraph.__init__

    def construct(g, m, kind, batch, width, stream, update):
        if m is not model or kind != "target":
            return init(g, m, kind, batch, width, stream, update)
        taps = Taps(m, batch, width)
        with taps.tracing():
            init(g, m, kind, batch, width, stream, update)
        g.taps = taps
        if not taps.entries or "head.output" not in taps.entries:
            raise RuntimeError("Expected untiled target vocab head with retained graph outputs")

    with patch.object(DecodeGraph, "__init__", construct):
        yield


@dataclass
class Packet:
    ids: torch.Tensor
    starts: list
    counts: list
    width: int
    outputs: torch.Tensor


def selected_column(packet, row, index, prefix):
    col = index - 1 - (packet.starts[row] - prefix)
    if not 0 <= col < packet.width:
        raise AssertionError((row, index, col))
    return col


def max_over_ranks(tensor):
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.tolist()


def inspect(args, m, prompts):
    n = len(prompts)
    length = prompts[0].size(1)
    assert all(t.shape == (1, length) for t in prompts)
    rows = list(range(n))
    with graph_taps(m):
        capture(m, [n])
        one = single(m, n)
    # Keep exactly the page numbering of the original 8,192-token audit
    # even though this run checks just the beginning of the output.
    stride = (length + 8192 + 127 + 2 * m.draft) // 128
    assert stride * n <= m.layout.num_blocks
    m.layout.blocks.zero_()
    table = m.layout.blocks[:n, :stride]
    table.copy_(torch.arange(table.numel(), device=m.device, dtype=table.dtype).reshape(n, stride))

    def prefill():
        r = Runner(m)
        initial = [r.prefill([i], ids, [0])[0] for i, ids in enumerate(prompts)]
        return r, initial

    r, sequences = prefill()
    initial = [t[0] for t in sequences]
    packets, lookup = [], [{} for _ in rows]
    hidden = m.embed.new_empty((args.tokens, n, m.cfg.hidden_size))
    if not m.rank:
        emit(
            phase="captured",
            prompt=length,
            n=n,
            stride=stride,
            widths=m.decode_widths(n),
            single_taps=len(one.taps.entries),
        )
    while min(map(len, sequences)) < args.tokens:
        starts = r.positions[:n].copy()
        counts = r.counts[:n].copy()
        chunks = r.decode(rows)
        width = r.last_width
        graph = m.graphs["target", n, width]
        h, pred = graph.result
        packet = Packet(graph.inputs.tokens.clone(), starts, counts, width, h.clone())
        # Independently check that every compared column was a real
        # target prediction on the exact preceding accepted token.
        source, predicted = graph.b.ids.tolist(), pred.tolist()
        for i, chunk in enumerate(chunks):
            pos = len(sequences[i])
            assert pos - 1 + length == starts[i]
            assert chunk and chunk == predicted[i][: len(chunk)]
            assert [sequences[i][-1], *chunk[:-1]] == source[i][: len(chunk)]
            take = min(len(chunk), max(0, args.tokens - pos))
            if take:
                hidden[pos : pos + take, i].copy_(h[i, :take])
                for j in range(pos, pos + take):
                    lookup[i][j] = len(packets)
            sequences[i].extend(chunk)
        packets.append(packet)
    forced = torch.tensor([s[: args.tokens] for s in sequences], device=m.device).T.contiguous()
    _, first = prefill()
    if [x[0] for x in first] != initial:
        raise AssertionError("Prefill changed the first token")
    pending = torch.zeros((m.layout.slots, 1), device=m.device, dtype=torch.long)
    hidden_bad = [[] for _ in rows]
    token_bad = [[] for _ in rows]
    labels = {}
    samples = {}
    for j in range(1, args.tokens):
        pending[:n, 0].copy_(forced[j - 1])
        b = one.inputs.stage(pending, rows, [length + j - 1] * n, [1] * n)
        h, token = one.replay(b)
        diff = torch.stack([(hidden[j] != h[:, 0]).sum(-1), (token[:, 0] != forced[j]).long()])
        hd, td = max_over_ranks(diff)
        for i in rows:
            if hd[i]:
                hidden_bad[i].append(j)
                labels.setdefault("first_hidden", (i, j))
            if td[i]:
                token_bad[i].append(j)
                labels.setdefault("first_top1", (i, j))
        if j == 1:
            labels.setdefault("first_query", (0, 1))
        if j in args.at:
            labels["requested_" + str(j)] = (args.row, j)
        for i, index in labels.values():
            if j == index and (i, j) not in samples:
                samples[i, j] = one.taps.snapshot(i, 0, j, stride, length)
    if not m.rank:
        emit(
            phase="teacher",
            packets=len(packets),
            hidden_counts=list(map(len, hidden_bad)),
            token_counts=list(map(len, token_bad)),
            first_hidden=[v[:6] for v in hidden_bad],
            first_top1=[v[:6] for v in token_bad],
            selected=labels,
        )
    requests = defaultdict(list)
    for i, j in samples:
        requests[lookup[i][j]].append((i, j))
    # Replay the *actual* original target packets, including rejected tokens,
    # previous-iteration acceptance and the four different absolute lengths.
    # No change to the verifier, no reconstructed draft and no MTP needed.
    _, first = prefill()
    assert [x[0] for x in first] == initial
    for k, record in enumerate(packets):
        graph = m.graphs["target", n, record.width]
        b = graph.inputs.stage(record.ids, rows, record.starts, record.counts)
        result, _ = graph.replay(b)
        drift = max_over_ranks((result != record.outputs).sum().reshape(1))[0]
        if drift:
            raise AssertionError(f"Nonrepeatable target graph packet {k}, {drift} hidden values")
        for i, j in requests.get(k, []):
            c = selected_column(record, i, j, length)
            wide, cache = graph.taps.snapshot(i, c, j, stride, length)
            ref, ref_cache = samples[i, j]
            values = differences(wide, ref)
            state = differences(cache, ref_cache, limit=4)
            checks = graph.taps.fia_check(graph, i, c, ref, wide) if not args.skip_fia else {}
            for rank in range(m.tp):
                dist.barrier()
                if rank == m.rank:
                    emit(
                        phase="tap",
                        packet=k,
                        row=i,
                        index=j,
                        column=c,
                        width=record.width,
                        previous_accept=record.counts,
                        starts=record.starts,
                        activations=values,
                        checkpoint=state,
                        local_single_fia_vs_packet_and_teacher=checks,
                    )
        if k >= max(requests):
            break


@torch.inference_mode()
def main():
    import torch_npu  # noqa: F401

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--batch", type=int, choices=range(1, 5), default=4)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--row", type=int, default=2)
    p.add_argument("--at", nargs="*", type=int, default=[])
    p.add_argument("--skip-fia", action="store_true")
    args = p.parse_args()
    if not 2 <= args.tokens <= 4096 or (args.at and not 0 <= args.row < args.batch):
        p.error("Use a 2..4096 token prefix and a valid zero-based row")
    if os.getenv("QWEN_GRAPH_INPUTS") != "1" or os.getenv("QWEN_P2P_DECODE") != "1":
        p.error("Use the S1 environment with graph inputs and P2P decode")
    torch.set_num_threads(1)
    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        chosen = cases(args)
        prompts = [torch.tensor([x["prompt"]], device=device) for x, _ in chosen]
        model = Model(
            args.model,
            device=device,
            slots=8,
            max_length=75808,
            kv_tokens=147456,
            draft=15,
            dtype=torch.bfloat16,
            ssm_dtype=torch.bfloat16,
            gdn_backend="infer_ops",
        )
        inspect(args, model, prompts)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

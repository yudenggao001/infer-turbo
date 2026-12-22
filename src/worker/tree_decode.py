# SPDX-License-Identifier: Apache-2.0
"""Opt-in V2 DSpark5 greedy tree verification for Qwen3.6-27B on Ascend.

Adapted from SpecPilot D1/D4 (StargazerX0/SpecPilot 1058dc2). Existing
six-token causal graphs are reused, with at most one fork per winning path.
"""
import os
from collections import Counter

import torch

from .tree_budget import ReplayMismatch, check_commit, matches, plan
from .tree_gdn import Journal

B, MS = 128, 32


def select_chain(base, anchor, w1, w2, remap, table, branches=False):
    n, steps, _ = base.shape
    base_ids = torch.topk(base, B, dim=-1, sorted=False).indices
    prev = anchor.long()
    selected, options, values = [], [], []
    for i in range(steps):
        static_ids = torch.index_select(table, 0, prev).long()
        ids = torch.cat((base_ids[:, i], static_ids), dim=-1)
        rows = torch.index_select(w2, 0, ids.reshape(-1)).view(n, B + MS, -1)
        pred = torch.index_select(w1, 0, prev)
        bias = torch.bmm(rows, pred.unsqueeze(-1)).squeeze(-1)
        scores = base[:, i].gather(1, ids) + bias.float()
        best = scores.argmax(-1, keepdim=True)
        draft = ids.gather(1, best)
        prev = torch.index_select(remap, 0, draft.flatten())
        selected.append(draft)
        if branches:
            options.append(ids)
            values.append(scores)
    picked = torch.cat(selected, dim=1)
    primary = remap.index_select(0, picked.flatten()).view(n, steps)
    if not branches:
        return primary
    # A token can occur in both lists. Mask ALL copies before selecting siblings.
    ids = torch.stack(options, 1)
    scores = torch.stack(values, 1)
    mask = ids == picked.unsqueeze(-1)
    other = scores.masked_fill(mask, -torch.inf)
    index = other.argmax(-1, keepdim=True)
    second = remap.index_select(0, ids.gather(2, index).flatten()).view(n, steps)
    gap = scores.amax(2) - other.gather(2, index).squeeze(-1)
    return primary, second, gap


def _patch_proposer(C):
    old_load = C.load_draft_model
    old_sample = C._sample_sequential
    old_propose = C.propose

    def load(self, *a, **kw):
        model = old_load(self, *a, **kw)
        assert self.num_speculative_steps == 5 and self.sample_from_anchor
        assert self.draft_logits is None and not self.enable_adaptive_verification
        assert self._draft_topk is None
        from safetensors import safe_open
        with safe_open(os.environ['SPECPILOT_DRAFT_WEIGHTS'], framework='pt', device='cpu') as f:
            w1 = f.get_tensor('markov_head.markov_w1.weight')
            w2 = f.get_tensor('markov_head.markov_w2.weight')
            remap = f.get_tensor('d2t').long()+torch.arange(64000)
            assert w1.shape==(248320,256) and w2.shape==(64000,256)
            assert remap.min()>=0 and remap.max()<w1.shape[0] and remap.unique().numel()==64000
            self._pilot_state = (w1.to(self.device),w2.to(self.device),remap.to(self.device))
        with safe_open(os.environ['SPECPILOT_UNION'], framework='pt', device='cpu') as f:
            ids = f.get_tensor('indices')
            assert ids.shape == (248320,MS) and ids.min()>=0 and ids.max()<64000
            self._pilot_state += (ids.to(self.device),)
        self._pilot_calls = torch.zeros(1,dtype=torch.int32,device=self.device)

        def buf(*shape, dtype=torch.float32):
            return torch.empty(self.max_num_reqs, 5, *shape, device=self.device, dtype=dtype)

        self._tree_base = buf(64000)
        self._tree_alt = buf(dtype=torch.int32)
        self._tree_gap = buf()
        self._tree_requests = {}
        return model

    def sample(self, n, hidden):
        if not n:
            return old_sample(self, n, hidden)
        base = self.model.compute_draft_logits(hidden[self.sample_indices[:n * 5]])
        assert base.shape == (n * 5, 64000)
        base = base.view(n, 5, -1)
        anchor = self.input_buffers.input_ids[self._anchor_idx[:n]]
        path, alt, gap = select_chain(base, anchor, *self._pilot_state, branches=True)
        self.draft_tokens[:n, :5].copy_(path)
        self._tree_alt[:n].copy_(alt)
        self._tree_gap[:n].copy_(gap)
        self._tree_base[:n].copy_(base)
        self._pilot_calls.add_(1)

    def propose(self, input_batch, *a, **kw):
        result = old_propose(self, input_batch, *a, **kw)
        # Only the immediately preceding proposal owns these graph buffers.
        self._tree_requests = {rid: i for i, rid in enumerate(input_batch.req_ids)}
        return result

    C.load_draft_model = load
    C._sample_sequential = sample
    C.propose = propose


def _plan(r, b, stats, cadence):
    spec = r.speculator
    order = spec._tree_requests
    if any(k not in order for k in b.req_ids):
        stats["missing"] += 1
        return None
    rows = [order[k] for k in b.req_ids]
    n = b.num_reqs
    size = len(order)
    # Exchange only small integer ids/float margins. All ids fit fp32 exactly.
    meta = torch.stack((spec.draft_tokens[:size, :5].float(),
                        spec._tree_alt[:size].float(), spec._tree_gap[:size]), dim=1)
    from vllm.distributed.parallel_state import get_tp_group
    meta = get_tp_group().broadcast(meta, src=0).cpu().tolist()
    primary, sibling, gaps = zip(*(meta[i] for i in rows))
    ids = b.input_ids[:n * 6].view(n, 6).cpu().tolist()
    if any(list(map(int, x[1:])) != p for x, p in zip(ids, primary)):
        stats["stale"] += 1
        return None
    if any(r.sampler.sampling_states.temperature.gpu[b.idx_mapping].cpu().tolist()):
        raise RuntimeError("SpecPilot tree requires greedy requests")
    candidates, limit = plan(primary, sibling, gaps, (cadence - 1) / 6)
    stats["budget"] += limit
    stats["allocated"] += sum(f.cost for f in candidates.values())
    stats["edges"] += len(candidates)
    if not candidates:
        return None
    if not hasattr(r, "_tree_journal"):
        ctx = r.vllm_config.compilation_config.static_forward_context
        layers = [(k, layer.kv_cache) for k, layer in ctx.items()
                  if hasattr(layer, "_mega_gdn_prefill_rows")]
        assert len(layers) == 48, len(layers)
        print("Tree GDN", len(layers), [list(t.shape) for t in layers[0][1]], flush=True)
        r._tree_journal = Journal(layers, spec.max_num_reqs)
    r._tree_journal.snapshot(r.model_state.attn_metadata, n)
    stats["snapshots"] += 1
    stats["snapshot_rows"] += n
    return rows, ids, candidates


def _sampled(result, n):
    samples, counts, _ = result
    rows = torch.cat((counts[:n, None].int(), samples.sampled_token_ids[:n].int()), 1)
    return [row[1:1 + row[0]] for row in rows.cpu().tolist()]


def _expand(spec, rows, ids, hits, target):
    """Materialize the matched sibling and recompute its Markov suffix."""
    branches = torch.tensor(ids, dtype=target.dtype, device=target.device)
    for f in hits:
        pos = f.depth + 1
        branches[f.row, pos] = f.token
        if pos < 5:
            idx = rows[f.row]
            suffix = select_chain(spec._tree_base[idx:idx + 1, pos:],
                                  branches[f.row, pos:pos + 1], *spec._pilot_state)
            branches[f.row, pos + 1:].copy_(suffix[0])
    from vllm.distributed.parallel_state import get_tp_group
    target[:len(ids) * 6].copy_(get_tp_group().broadcast(branches, src=0).flatten())


def install():
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager as Graph
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner as Runner
    from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator as C

    if getattr(C, "_tree_installed", False):
        return
    _patch_proposer(C)
    old_inputs, old_run, old_sample = Runner.prepare_inputs, Graph.run_fullgraph, Runner.sample

    def prepare_inputs(self, *args, **kwargs):
        b = old_inputs(self, *args, **kwargs)
        self._tree_batch = b
        self._tree_tx = None
        return b

    def run_graph(self, desc):
        r = self.model_runner
        b = getattr(r, "_tree_batch", None)
        r._tree_batch = None
        if (b is None or not isinstance(r.speculator, C) or b.has_prefill
                or b.has_structured_output_reqs or b.num_reqs == 0
                or b.num_draft_tokens != 5 * b.num_reqs or b.num_tokens != 6 * b.num_reqs
                or not (b.num_scheduled_tokens == 6).all()):
            return old_run(self, desc)
        if not hasattr(r, "_tree_stats"):
            assert r.dp_size == 1 and r.pp_handler is None and r.pcp_manager is None
            r._tree_stats = Counter()
            r._tree_pressure = 0.0
        stats = r._tree_stats
        stats["eligible"] += 1
        stats["eligible_rows"] += b.num_reqs
        stats["base_graph_rows"] += desc.num_tokens
        # Increase spacing when a replay displaces a large batch or replay rate
        # is high. Checkpointing and a second graph launch both have real cost.
        cadence = 2 + (b.num_reqs - 1) // 3 + int(3 * r._tree_pressure)
        if stats["eligible"] % cadence:
            return old_run(self, desc)
        stats["planned"] += 1
        tx = _plan(r, b, stats, cadence)
        if tx is not None:
            r._tree_tx = (self, desc, b, tx)
        return old_run(self, desc)

    def verify(r, hidden_states, input_batch, grammar_output):
        result = old_sample(r, hidden_states, input_batch, grammar_output)
        txn = getattr(r, "_tree_tx", None)
        r._tree_tx = None
        if txn is None:
            return result
        manager, desc, b, (rows, ids, forks) = txn
        assert b is input_batch and grammar_output is None
        stats = r._tree_stats
        before = _sampled(result, b.num_reqs)
        hits = matches(forks, before)
        r._tree_pressure = 0.9 * r._tree_pressure + 0.1 * bool(hits)
        # Qualify a clean, identical replay before timing. Real branch commits
        # are also checked against the original target prefix on every switch.
        audit = stats["audits"] < 2
        if not hits and not audit:
            return result
        if hits:
            _expand(r.speculator, rows, ids, hits, b.input_ids)
        journal = r._tree_journal

        def replay():
            journal.restore()
            out = old_run(manager, desc)
            new_hidden = out[0] if isinstance(out, tuple) else out
            assert new_hidden.data_ptr() == hidden_states.data_ptr()
            return old_sample(r, new_hidden, b, grammar_output)

        if hits:
            result = replay()
            after = _sampled(result, b.num_reqs)
            stats["replays"] += 1
            stats["replay_graph_rows"] += desc.num_tokens
            stats["prefix_checked"] += b.num_reqs
            stats["expanded"] += sum(f.cost for f in hits)
            try:
                gain = check_commit(before, after, hits)
            except ReplayMismatch as err:
                # No sample has left the runner. Never combine old target
                # decisions with new KV/SSM writes. Discard the entire attempt,
                # restore the original graph input and journal, and sample
                # a clean native forward (including its matching hidden states).
                stats["fallbacks"] += 1
                kind = "changed" if err.switched else "peer"
                stats["mismatch_" + kind] += 1
                stats["discarded"] += len(hits)
                stats["replay_graph_rows"] += desc.num_tokens
                b.input_ids[:6 * b.num_reqs].copy_(torch.tensor(
                    ids, device=b.input_ids.device, dtype=b.input_ids.dtype).flatten())
                result = replay()
                clean = _sampled(result, b.num_reqs)
                stats["clean_drift"] += int(clean != before)
                if stats["fallbacks"] <= 3:
                    print("Tree rollback", kind, err.row, "restored", clean == before, flush=True)
            else:
                stats["extra_accepted"] += gain
                stats["switches"] += len(hits)
                for f in hits:
                    stats[f"depth{f.depth}"] += 1
        if audit:
            state = journal.audit()
            hidden = hidden_states[:b.num_tokens].clone()
            expected = _sampled(result, b.num_reqs)
            result = replay()
            assert _sampled(result, b.num_reqs) == expected
            assert torch.equal(hidden_states[:b.num_tokens], hidden)
            assert torch.equal(journal.audit().view(torch.int16), state.view(torch.int16))
            stats["audits"] += 1
            print("Tree state replay audit passed", b.num_reqs, flush=True)
        return result

    Runner.prepare_inputs = prepare_inputs
    Runner.sample = verify
    Graph.run_fullgraph = run_graph
    C._tree_installed = True

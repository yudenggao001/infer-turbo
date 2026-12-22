# SPDX-License-Identifier: Apache-2.0
"""Six-row native tree. Row 0 is the anchor and row 5 can be a sibling."""
import os

import torch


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


def allocate(gaps):
    """Spend the last node on the highest expected extra accepted token.

    Compare P(reach parent)*P(second|parent) for each possible fork to
    P(accept the full chain). The leading five rows are always shared.
    """
    p = torch.sigmoid(gaps.float())
    reach = torch.ones_like(p[:, 0])
    values = []
    for step in range(5):
        values.append(reach * (1 - p[:, step]) if step < 4 else reach * p[:, step])
        reach = reach * p[:, step]
    # Prefer the primary path on ties. Margins are proxies, not calibrated.
    scores = torch.stack(values, 1)
    fork = scores[:, :4].argmax(1, keepdim=True)
    best = scores.gather(1, fork)
    return torch.where(best > scores[:, 4:5], fork, torch.full_like(fork, 4)).flatten().int()


def tree_mask(columns, lengths, parents, query_rows):
    """Physical slots stay consecutive. Only row 5 can skip preceding keys."""
    query_rows = query_rows.reshape(1,6,1)
    end = lengths[:, None, None] - 6
    limit = end + torch.where(query_rows == 5, parents[:, None, None], query_rows)
    return ((columns > limit) & (columns != end + query_rows)).unsqueeze(1)


def choose(tokens, predictions, parents, offsets):
    """Longest prefix in the tree plus the bonus from its own target row."""
    match = predictions[:, :5] == tokens[:, 1:]
    pos = torch.where(match, 5, offsets[None, :5]).amin(dim=1)
    branched = parents < 4
    hit = branched & (pos == parents) & (
        predictions.gather(1, parents.long()[:, None]).flatten() == tokens[:, 5])
    # A rejected sibling is not a possible continuation of the primary chain.
    accepted = torch.where(branched & (pos == 5), 4, pos)
    target = torch.where(hit, parents + 1, -1).int()
    count = (accepted + hit.int() + 1).int()
    output = torch.where(offsets[None, :] == target[:, None], predictions[:, 5:6], predictions)
    return output.int(), count, target


def compact(x, dst, n):
    """Copy a leaf to its accepted position. Do not touch a neighboring row."""
    view = x[:n*6].view(n, 6, -1)
    dest = torch.where(dst >= 0, dst, 5).long()
    ix = dest[:, None, None].expand(-1, 1, view.shape[2])
    view.scatter_(1, ix, view[:, 5:6].clone())


def patch_proposer(C, setup):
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

        setup(self)
        return model

    def sample(self, n, hidden):
        if not n:
            return old_sample(self, n, hidden)
        raw = self.model.compute_draft_logits(hidden[self.sample_indices[:n * 5]])
        anchor = self.input_buffers.input_ids[self._anchor_idx[:n]]
        main, alt, gaps = select_chain(raw.view(n, 5, -1), anchor, *self._pilot_state, branches=True)
        parent = allocate(gaps)
        sibling = alt.gather(1, parent.long()[:, None])
        self.draft_tokens[:n, :5].copy_(main)
        self._nodes[:n].copy_(torch.cat([main.int(), parent[:, None], sibling.int()], 1))
        self._pilot_calls.add_(1)

    def propose(self, input_batch, *args, **kwargs):
        path = old_propose(self, input_batch, *args, **kwargs)
        # Keep the actual primary chain for mixed and non-graph steps.
        n = input_batch.num_reqs
        self._by_slot[input_batch.idx_mapping] = self._nodes[:n]
        return path

    C.load_draft_model = load
    C._sample_sequential = sample
    C.propose = propose

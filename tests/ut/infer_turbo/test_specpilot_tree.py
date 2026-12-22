# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace as NS

import torch

from infer_turbo.worker.tree_budget import Fork, check_commit, matches, plan
from infer_turbo.worker.tree_decode import select_chain
from infer_turbo.worker.tree_gdn import Journal, read_pages


class TestTree(unittest.TestCase):
    def test_shared_prefix_and_budget(self):
        chain = [[1] * 5] * 4
        siblings = [[2] * 5] * 4
        gaps = [[25] * 5, [0, 1, 2, 3, 4], [1, 0, 2, 4, 0], [1, 3, 0, 4, 1]]
        choices, limit = plan(chain, siblings, gaps, 0)
        self.assertLessEqual(sum(x.cost for x in choices.values()), limit)
        self.assertTrue(all(r != 0 for r, d in choices))
        self.assertGreater(len(choices), len({r for r, d in choices}))
        self.assertLess(plan(chain, siblings, gaps, 1)[1], limit)
        self.assertFalse(plan(chain, siblings, [[20] * 5] * 4, 0)[0])

    def test_commit_only_first_rejection(self):
        f = Fork(0, 1, 2, 0.1)
        paths = {(0, 1): f, (1, 0): Fork(1, 0, 3, 0.2)}
        targets = [[1, 2], [3, 4]]
        self.assertEqual(matches(paths, targets), [f])
        self.assertEqual(check_commit(targets, [[1, 2, 7], [3, 4]], [f]), 1)
        for wrong in ([[1, 2], [3, 4]], [[1, 3, 7], [3, 4]], [[1, 2, 7], [1, 4]]):
            with self.assertRaises(RuntimeError):
                check_commit(targets, wrong, [f])

    def test_dedup_and_recondition(self):
        # id 0 is in both shortlists. Fork at 0 -> 1 must lead to 2 next.
        base = torch.zeros(2, 5, 128)
        base[:, :, 0], base[:, :, 1] = 3, 2
        w1, w2 = torch.zeros(128, 1), torch.zeros(128, 1)
        w1[1] = 2
        w2[2] = 3
        state = w1, w2, torch.arange(128), torch.arange(32).repeat(128, 1).int()
        lead, sib, gap = select_chain(base, torch.zeros(2), *state, branches=True)
        self.assertTrue((lead == 0).all() and (sib == 1).all() and (gap == 1).all())
        suffix = select_chain(base[:, 1:], sib[:, 0], *state)
        self.assertEqual(suffix.tolist(), [[2, 0, 0, 0]] * 2)

    def test_failed_switch_resamples_original_transaction(self):
        from collections import Counter
        import sys
        from unittest.mock import patch
        from infer_turbo.worker import tree_decode as decode

        hidden = torch.tensor([5])
        tokens = torch.tensor([5, 1, 1, 1, 1, 1, 9, 3, 3, 3, 3, 3])
        original = tokens.clone()
        batch = NS(num_reqs=2, input_ids=tokens)
        calls = []

        class Runner:
            def prepare_inputs(self):
                pass

            def sample(self, h, b, grammar):
                # An otherwise valid switched row, but an unaffected row drifted.
                switched = int(b.input_ids[1]) == 2
                calls.append(switched)
                v = [[2, 6], [4, 0]] if switched else [[2, 0], [5, 0]]
                return NS(sampled_token_ids=torch.tensor(v)), torch.tensor([1 + int(switched), 1]), None

        class Graph:
            def run_fullgraph(self, desc):
                hidden.fill_(tokens[1].item())
                return hidden

        class Spec:
            load_draft_model = _sample_sequential = propose = None

        fake = {
            "vllm_ascend.worker.v2.aclgraph_utils": NS(ModelAclGraphManager=Graph),
            "vllm_ascend.worker.v2.model_runner": NS(NPUModelRunner=Runner),
            "vllm_ascend.worker.v2.spec_decode.dspark.speculator": NS(AscendDSparkSpeculator=Spec),
        }
        runner = Runner()
        runner.speculator = Spec()
        runner._tree_stats = Counter(audits=2)
        runner._tree_pressure = 0.0
        restores = []
        runner._tree_journal = NS(restore=lambda: restores.append(True))
        tx = ([0, 1], tokens.view(2, 6).tolist(), {(0, 0): Fork(0, 0, 2, 0.3)})
        runner._tree_tx = Graph(), NS(num_tokens=12), batch, tx
        with patch.dict(sys.modules, fake), patch.object(
                decode, "_expand", lambda *args: tokens.__setitem__(1, 2)):
            decode.install()
            out = runner.sample(hidden, batch, None)
        self.assertEqual(decode._sampled(out, 2), [[2], [5]])
        self.assertEqual(calls, [False, True, False])
        self.assertEqual(len(restores), 2)
        self.assertTrue(torch.equal(tokens, original))
        self.assertEqual(hidden.item(), 1)
        self.assertEqual(runner._tree_stats["fallbacks"], 1)
        self.assertEqual(runner._tree_stats["mismatch_peer"], 1)
        self.assertEqual(runner._tree_stats["clean_drift"], 0)
        self.assertEqual(runner._tree_stats["replay_graph_rows"], 24)
        self.assertEqual(runner._tree_stats["switches"], 0)

    def test_page_read_guard(self):
        rows = [[5, 3, 1, 6, 2, 4], [8, 7, 9, 12, 11, 10]]
        self.assertEqual(read_pages(rows, [2, 6], 13), [(5, 3), (8, 10)])
        for pages, accepted in [(rows, [2, 7]), (rows, [0, 3]), (rows * 2, [1] * 4),
                                ([[0, 1, 2, 3, 4, 5]], [1]), ([[1] * 6], [1])]:
            with self.assertRaises(ValueError):
                read_pages(pages, accepted, 13)

    def test_rollback_and_commit(self):
        import copy
        pages = torch.tensor([[5, 3, 1, 6, 2, 4], [8, 7, 9, 12, 11, 10]])
        acc = torch.tensor([3, 6])
        meta = NS(spec_decode_metadata=NS(spec_causal_conv1d=NS(
            cache_indices=pages, num_accepted_tokens=acc)))
        banks = [(torch.randn(14, 20)[:, 2:18].view(14, 4, 4),
                  torch.randn(14, 32)[:, 4:28].view(14, 2, 3, 4)) for _ in range(2)]
        expected = copy.deepcopy(banks)
        journal = Journal(list(enumerate(banks)), 3)

        def run(layers, paths):
            for c, s in layers:
                for row, ids, a in zip(pages.tolist(), paths, acc.tolist()):
                    h = s[row[a - 1]].clone()
                    for p, t in zip(row, ids):
                        c[row[0]].mul_(0.9).add_(t)
                        h = 0.3 * h + t * c[row[0]].mean()
                        s[p].copy_(h)

        original = [[1, 2, 3, 4, 5, 6], [2] * 6]
        winner = [[1, 2, 9, 8, 7, 6], [2] * 6]
        journal.snapshot({0: meta, 1: meta}, 2)
        run(banks, original)
        journal.restore()
        run(banks, winner)
        run(expected, winner)
        for actual, ref in zip(banks, expected):
            for x, y in zip(actual, ref):
                self.assertTrue(torch.equal(x, y))


if __name__ == "__main__":
    unittest.main()

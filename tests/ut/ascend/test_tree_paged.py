# SPDX-License-Identifier: Apache-2.0
"""Compare rollback + winning path to a clean bank and a CPU serial recurrence."""
import unittest
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F

from infer_turbo.worker.tree_gdn import Journal


class TestTreePagedNPU(unittest.TestCase):
    def test_switch(self):
        import torch_npu  # noqa: F401
        import xllm_ops
        from infer_turbo.ops.mega_gdn import _prepare_device, run_paged_gdn

        torch.manual_seed(953)
        torch.set_num_threads(1)
        xllm_ops.initialize()
        d, nv, c = 128, 2, 512
        shape = ((12, c), (12, nv, d), (12, nv), (12, nv))
        primary = tuple(torch.randn(s).bfloat16() for s in shape)
        winner = tuple(t.clone() for t in primary)
        for v in winner:
            v[2:6].normal_()
        weight = torch.randn(4, c).bfloat16()
        norm = torch.rand(d).bfloat16()
        alog, bias = torch.randn(nv), torch.randn(nv)
        pages = [[5, 3, 1, 6, 2, 4], [8, 7, 9, 12, 11, 10]]
        acc = [3, 6]
        conv = torch.randn(14, 8 * c + 64).bfloat16()
        ssm = (0.01 * torch.randn(14, nv * d * d + 64)).bfloat16()

        def i32(values):
            return torch.tensor(values, device="npu", dtype=torch.int32)

        spec = NS(cache_indices=i32(pages), query_start_loc=i32([0, 6, 12]),
                  num_accepted_tokens=i32(acc))
        meta = NS(num_prefills=0, num_decodes=0, spec_decode_metadata=NS(spec_causal_conv1d=spec))

        def views(x, y):
            return x[:, 32:-32].view(14, 8, c), y[:, 32:-32].view(14, nv, d, d)

        def launch(inputs, cache):
            args = tuple(x.npu() for x in inputs)
            out = torch.empty_like(args[1])
            state = weight.npu(), cache[0], alog.npu(), bias.npu(), cache[1], norm.npu()
            run_paged_gdn(xllm_ops, meta, args, state, out)
            return out.cpu()

        bank = conv.npu(), ssm.npu()
        clean = conv.npu(), ssm.npu()
        dev = views(*bank)
        _prepare_device(dev[0].device, c, nv, 1024)
        log = Journal([("layer", dev)], 2)
        log.snapshot({"layer": meta}, 2)
        original = launch(primary, dev)
        log.restore()
        result = launch(winner, dev)
        self.assertTrue(torch.equal(result, launch(winner, views(*clean))))
        self.assertFalse(torch.equal(result[2:6], original[2:6]))
        self.assertTrue(torch.equal(result[6:], original[6:]))
        for x, y in zip(bank, clean):
            self.assertTrue(torch.equal(x.cpu(), y.cpu()))
        cv, hs = views(conv, ssm)
        qkv, z, b, a = winner
        expected, saved = [], []
        for row, ids in enumerate(pages):
            start = acc[row] - 1
            hist = cv[ids[0], start:start + 3].float()
            h = hs[ids[start]].float()
            for t in range(row * 6, (row + 1) * 6):
                window = torch.cat((hist, qkv[t:t+1].float()))
                hist = window[1:]
                y = F.silu((window * weight.float()).sum(0)).bfloat16().float()
                q, k, v = y.split((d, d, nv * d))
                q = q * torch.rsqrt(q.square().sum() + 1e-6) / d**0.5
                k = k * torch.rsqrt(k.square().sum() + 1e-6)
                decay = torch.exp(-alog.exp() * F.softplus(a[t].float() + bias))
                h = h * decay[:, None, None]
                delta = (v.view(nv, d) - k @ h) * b[t].float().sigmoid()[:, None]
                h = h + k[:, None] * delta[:, None, :]
                core = q @ h
                expected.append(core * torch.rsqrt(core.square().mean(-1, keepdim=True) + 1e-6)
                                * norm.float() * F.silu(z[t].float()))
                saved.append(h)
        states = dev[1].cpu()[torch.tensor(pages).flatten()].float()
        expected, saved = torch.stack(expected), torch.stack(saved)
        print("output_max_abs", (result.float() - expected).abs().max().item(),
              "ssm_max_abs", (states - saved).abs().max().item())
        torch.testing.assert_close(result.float(), expected, rtol=0.08, atol=0.06)
        torch.testing.assert_close(states, saved, rtol=0.04, atol=0.015)


if __name__ == "__main__":
    unittest.main()

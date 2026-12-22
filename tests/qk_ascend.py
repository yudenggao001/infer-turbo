"""Exercise the installed Qwen38 fused preprocessor on the Qwen3.6 TP4 layout."""

import json

import torch
import torch_npu  # noqa: F401

from qwen_engine.fused_qk import FusedQK


@torch.inference_mode()
def run():
    torch.npu.set_device(0)
    from infer_ops.ops.attention import split_qkv_rmsnorm_rope

    op = FusedQK.__new__(FusedQK)
    op.op = split_qkv_rmsnorm_rope
    torch.manual_seed(473)

    def values(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16).to("npu:0")

    op.q, op.k, op.eps = values(256) * 0.25, values(256) * 0.125, 1e-6
    angles = values(23040, 32).float()
    op.cache = torch.cat([angles.cos(), angles.sin()], 1).bfloat16()
    for n in (1, 6, 24, 48, 64, 128, 160, 2048, 8192):
        qkv = values(1, n, 3584)
        positions = (torch.arange(n, dtype=torch.long) * 1723 % 23040).view(1, -1).to("npu:0")
        a = op(qkv, positions)
        qg, k, v = qkv.split([3072, 256, 256], -1)
        q, g = qg.unflatten(-1, (6, 512)).chunk(2, -1)
        c, s = op.cache.index_select(0, positions.flatten()).float().view(1, n, 1, 64).chunk(2, -1)

        def ref(x, w, c=c, s=s):
            y = torch.nn.functional.rms_norm(x.float(), (256,), 1 + w.float(), op.eps)
            u, t = y[..., :64].chunk(2, -1)
            return torch.cat([u * c - t * s, t * c + u * s, y[..., 64:]], -1).bfloat16()

        b = ref(q, op.q), ref(k.unsqueeze(2), op.k), v.unsqueeze(2), g
        stats = [float((x - y).abs().max()) for x, y in zip(a, b, strict=True)]
        width_equal = True
        if n <= 160:
            for idx in (0, n // 2, n - 1):
                one = op(qkv[:, idx : idx + 1], positions[:, idx : idx + 1])
                width_equal &= all(
                    torch.equal(x[:, idx : idx + 1], y) for x, y in zip(a, one, strict=True)
                )
        print(json.dumps({"rows": n, "max_abs": stats, "width_equal": width_equal}), flush=True)
        assert max(stats[:2]) <= 0.0625 and stats[2:] == [0.0, 0.0] and width_equal


if __name__ == "__main__":
    run()

# SPDX-License-Identifier: Apache-2.0
"""Optional TP4 packed target projections and single-card diagnostics."""

from pathlib import Path

import torch

# Output channels, input channels, count in one target pass.
SHAPES = {
    "down": (5120, 4352, 64),
    "qkvz": (4096, 5120, 48),
    "qkv": (3584, 5120, 16),
    "o": (5120, 1536, 16),
}
MODES = {"seq": 0, "pair": 1, "stream": 2}


def prepare():
    import torch_npu  # noqa: F401

    paths = list(Path(__file__).parent.glob("_mm22_op*.so"))
    if len(paths) != 1:
        raise RuntimeError("Need exactly one local _mm22_op*.so. Build with bash build.sh")
    torch.ops.load_library(str(paths[0].resolve()))
    return torch.ops.qwen_mm22.mm.default


class Target:
    """One controller shared by the main decoder's four eligible projection families."""

    def __init__(self, original, kernel):
        self.original = original
        self.kernel = kernel
        self.active = False

    def __call__(self, x, weight, scale, step):
        if self.active and 1 <= x.size(0) <= 32:
            return self.kernel(x, weight, scale, step, MODES["stream"])
        return self.original(x, weight, scale, step)


def prepare_target(model):
    """Resolve once before capture, leaving all MTP, gate and BF16 weights alone."""
    c = model.cfg
    if (
        model.tp != 4
        or model.device.type != "npu"
        or model.embed.dtype != torch.bfloat16
        or c.q4
        or c.num_experts
        or c.hidden_size != 5120
        or len(model.layers) != 64
    ):
        raise ValueError("QWEN_MM22=stream requires a dense Qwen3.x 27B BF16 NPU TP4 model")
    selected = []
    counts = dict.fromkeys(SHAPES, 0)
    for layer, kind in zip(model.layers, c.layer_types, strict=True):
        attn = layer.attn
        targets = [("down", layer.mlp.out)]
        if kind == "linear_attention":
            targets.append(("qkvz", attn.proj))
        elif kind == "full_attention":
            targets.extend([("qkv", attn.qkv), ("o", attn.o)])
        else:
            raise ValueError("QWEN_MM22 requires GDN or GQA attention")
        for name, proj in targets:
            n, k, _ = SHAPES[name]
            if (
                proj.packed_mm is None
                or proj.weight.dtype != torch.int8
                or tuple(proj.weight.shape) != (n // 128, k // 32, 128, 32)
                or proj.scale is None
                or proj.scale.dtype != torch.bfloat16
                or tuple(proj.scale.shape) != (n,)
                or (selected and selected[0].packed_mm is not proj.packed_mm)
            ):
                raise ValueError(f"QWEN_MM22 requires QWEN_W8A8_PACKED=1 and packed {name}")
            counts[name] += 1
            selected.append(proj)
    if any(counts[name] != shape[-1] for name, shape in SHAPES.items()):
        raise ValueError("QWEN_MM22 requires the TP4 48 GDN / 16 GQA layout")
    target = Target(selected[0].packed_mm, prepare())
    for proj in selected:
        proj.packed_mm = target
    return target


def real_weights(reader, name, rotate):
    """Reconstruct each projection through QwenInfer's TP4 reader."""
    c = reader.cfg
    kd = c.linear_num_key_heads * c.linear_key_head_dim
    vd = c.linear_num_value_heads * c.linear_value_head_dim
    layers = []
    for i, kind in enumerate(c.layer_types):
        p = f"layers.{i}."
        if name == "down":
            proj = reader.project((p + "mlp.down_proj", 1))
        elif name == "qkvz" and kind == "linear_attention":
            p += "linear_attn."
            proj = reader.project((p + "in_proj_qkv", 0, (kd, kd, vd)), (p + "in_proj_z", 0))
        elif name in ("qkv", "o") and kind == "full_attention":
            p += "self_attn."
            if name == "qkv":
                proj = reader.project(
                    (p + "q_proj", 0),
                    (p + "k_proj", 0, None, True),
                    (p + "v_proj", 0, None, True),
                )
            else:
                proj = reader.project((p + "o_proj", 1))
        else:
            continue
        if proj.packed_mm is None:
            raise ValueError(f"{name} has no packed W8A8 path")
        layers.append((proj.weight, proj.scale))
        if len(layers) == rotate:
            return layers
    raise ValueError(f"Too few {name} layers for --rotate={rotate}")

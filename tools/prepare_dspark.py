"""Add the matching reduced BF16 target head to a Qwen3 DSpark checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def prepare(target, draft, output):
    config = json.loads((draft / "config.json").read_bytes())
    if config["architectures"] != ["Qwen3DSparkModel"]:
        raise ValueError("Expected a Qwen3 DSpark draft")
    index = json.loads((target / "quant_model_weights.safetensors.index.json").read_bytes())
    key = "lm_head.weight"
    file = (target / index["weight_map"][key]).resolve()
    if not file.is_relative_to(target.resolve()):
        raise ValueError("Invalid target index")
    with safe_open(draft / "model.safetensors", framework="pt", device="cpu") as stream:
        tensors = {k: stream.get_tensor(k) for k in sorted(stream.keys())}
        metadata = stream.metadata()
    if key in tensors:
        raise ValueError("Draft already includes lm_head.weight")
    delta = tensors["d2t"]
    v = config["draft_vocab_size"]
    if delta.shape != (v,) or delta.dtype != torch.long:
        raise ValueError("Expected int64 offsets")
    ids = torch.arange(v) + delta
    if ids.unique().numel() != v or ids.min() < 0 or ids.max() >= config["vocab_size"]:
        raise ValueError("Invalid d2t offsets")
    with safe_open(file, framework="pt", device="cpu") as stream:
        head = stream.get_tensor(key)
        if (
            head.shape != (config["vocab_size"], config["hidden_size"])
            or head.dtype != torch.bfloat16
        ):
            raise ValueError("Expected a BF16 target head matching the draft")
        tensors[key] = head.index_select(0, ids)
    output.mkdir(parents=True, exist_ok=False)
    save_file(tensors, output / "model.safetensors", metadata=metadata)
    (output / "config.json").write_bytes((draft / "config.json").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))

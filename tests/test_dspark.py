"""Offline DSpark checks. No NPU or external model files needed."""

import functools
import json
import operator
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from qwen_engine.model import Model, Runner
from tests.tiny import tiny


def checkpoint(path):
    path.mkdir()
    config = {
        "architectures": ["Qwen3DSparkModel"],
        "num_hidden_layers": 2,
        "num_target_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "hidden_size": 16,
        "intermediate_size": 24,
        "layer_types": ["full_attention"] * 2,
        "hidden_act": "silu",
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000},
        "rms_norm_eps": 1e-6,
        "vocab_size": 128,
        "draft_vocab_size": 32,
        "max_position_embeddings": 8192,
        "block_size": 7,
        "markov_rank": 8,
        "markov_head_type": "vanilla",
        "dflash_config": {
            "target_layer_ids": [0, 1],
            "mask_token_id": 127,
            "projector_type": "dspark",
            "attention_mode": "gqa",
        },
    }
    (path / "config.json").write_text(json.dumps(config))
    g = torch.Generator().manual_seed(334)
    weights = {"d2t": torch.arange(32) * 3}

    def add(name, *dims):
        weights[name + ".weight"] = (
            torch.randn(dims, generator=g) * 0.12 if len(dims) > 1 else torch.ones(*dims)
        )

    add("fc", 16, 32)
    add("norm", 16)
    add("hidden_norm", 16)
    add("markov_head.markov_w1", 128, 8)
    add("markov_head.markov_w2", 32, 8)
    add("lm_head", 32, 16)
    for i in range(2):
        p = f"layers.{i}."
        add(p + "input_layernorm", 16)
        add(p + "post_attention_layernorm", 16)
        for k, s in zip("qkvo", (16, 8, 8, 16), strict=True):
            add(p + f"self_attn.{k}_proj", s, 16)
        for k in "qk":
            add(p + f"self_attn.{k}_norm", 4)
        for k in ("up", "gate"):
            add(p + f"mlp.{k}_proj", 24, 16)
        add(p + "mlp.down_proj", 16, 24)
    save_file(weights, path / "model.safetensors")
    return path


def build(tmp_path, **options):
    path = tiny(tmp_path / "target", quant=True)
    draft = checkpoint(tmp_path / "draft")
    return Model(path, slots=2, draft=7, max_length=256, dspark=draft, **options)


@pytest.mark.parametrize("pool", [False, True])
def test_verify_reject_and_reuse(tmp_path, pool):
    model = build(tmp_path, kv_tokens=512 if pool else None)
    if pool:
        model.layout.blocks[:, :2] = torch.tensor([[3, 0], [2, 1]])
    ordinary = Runner(Model(tmp_path / "target", slots=2, max_length=256))
    rows = [1, 0]
    prompts = torch.arange(2 * 125).reshape(2, 125) % 127
    expected = ordinary.prefill(rows, prompts, [0, 0])
    for _ in range(20):
        for row, part in zip(expected, ordinary.decode(rows), strict=True):
            row.extend(part)
    r = Runner(model)
    for _ in range(2):
        assert r.prefill(rows, prompts[:, :9], [0, 0], prompts[:, 9:10]) is None
        got = r.prefill(rows, prompts[:, 9:], [9, 9])
        assert (r.pending[:, 1:] % 4 == 0).all()
        # Cross a page boundary. Force all seven matches in row 1 and
        # immediate rejection in row 0, then verify fresh draft state.
        r.pending[1, 1:] = torch.tensor(expected[0][1:8])
        r.pending[0, 1] = (expected[1][1] + 1) % 128
        while min(map(len, got)) < 20:
            for dst, part in zip(got, r.decode(rows), strict=True):
                dst.extend(part)
        assert [x[:20] for x in got] == [x[:20] for x in expected]


def test_packed_prefix_and_draft_replay(tmp_path):
    model = build(tmp_path, kv_tokens=512)
    model.layout.blocks[:, :2] = torch.tensor([[2, 1], [0, 3]])
    prompts = [[7, 6, 5, 4], [5, 4, 8, 9, 10, 11, 3]]
    r = Runner(model)
    r.prefill(
        [1, 0], torch.tensor([functools.reduce(operator.iadd, prompts, [])]), [0, 0], lengths=[4, 7]
    )
    expected = r.pending.clone()
    # Rebuild one slot independently. No cross-request KV or shifted token.
    for row, prompt in zip([1, 0], prompts, strict=True):
        r.prefill([row], torch.tensor([prompt]), [0])
        assert torch.equal(expected[row], r.pending[row])
    r.decode([1, 0])
    for row, prompt in zip([1, 0], prompts, strict=True):
        n = r.counts[row]
        full = prompt + expected[row, :n].tolist()
        replay = Runner(model)
        replay.prefill([row], torch.tensor([full]), [0])
        assert torch.equal(r.pending[row], replay.pending[row])


def test_markov_feedback_and_offsets(tmp_path):
    d = build(tmp_path).dspark
    d.head.zero_()
    d.w1.zero_()
    d.w2.zero_()
    for i in range(7):
        d.w1[4 * i, i] = 1
        d.w2[i + 1, i] = 1
    token = d._sample(torch.zeros(7, 16), torch.tensor([[0]]))
    assert token.tolist() == [[4, 8, 12, 16, 20, 24, 28]]


def test_invalid_config_and_mapping(tmp_path):
    path = tiny(tmp_path / "target")
    draft = checkpoint(tmp_path / "draft")
    with pytest.raises(ValueError, match="Incompatible"):
        Model(path, dspark=draft, draft=8)
    with pytest.raises(ValueError, match="no MTP"):
        Model(path, dspark=draft, draft=5, mtp_steps=3)
    t = load_file(draft / "model.safetensors")
    t["d2t"][2] = -2
    save_file(t, draft / "model.safetensors")
    with pytest.raises(ValueError, match="d2t"):
        Model(path, dspark=draft, draft=7)


def test_build_reduced_head(tmp_path):
    from tools.prepare_dspark import prepare

    draft = checkpoint(tmp_path / "draft")
    original = load_file(draft / "model.safetensors")
    original.pop("lm_head.weight")
    save_file(original, draft / "model.safetensors")
    head = torch.arange(128).view(-1, 1).repeat(1, 16).bfloat16()
    save_file({"lm_head.weight": head}, tmp_path / "weights.safetensors")
    index = {"weight_map": {"lm_head.weight": "weights.safetensors"}}
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(json.dumps(index))
    path = tmp_path / "packed"
    prepare(tmp_path, draft, path)
    packed = load_file(path / "model.safetensors")
    assert torch.equal(packed["lm_head.weight"], head[::4])
    assert all(torch.equal(packed[k], t) for k, t in original.items())
    with pytest.raises(FileExistsError):
        prepare(tmp_path, draft, path)


def test_full_accuracy_boundary():
    from tools.evaluation.dspark_gate import evaluate

    path = Path(__file__).resolve().parents[1] / "results/0.1.31-native-full-comparison.json"
    saved = json.loads(path.read_bytes())
    baseline = saved["native"]
    other = saved["qweninfer"]
    gsm, lb = other["gsm8k"], other["longbench_v1"]
    report = evaluate(gsm, lb, baseline)
    assert report["minimum_correct"] == 1271 and report["minimum_macro"] == 52.0043
    assert evaluate(dict(gsm, correct=1271), lb, baseline)["passed"]
    assert not evaluate(dict(gsm, correct=1270), lb, baseline)["passed"]
    # A 10.5-point drop on one of 21 equally weighted tasks is exactly 0.5.
    edge = json.loads(json.dumps(baseline["longbench_v1"]))
    edge["tasks"]["qasper"]["score"] -= 10.5
    edge["macro"] = report["minimum_macro"]
    assert evaluate(gsm, edge, baseline)["passed"]
    lb["tasks"]["qasper"]["score"] -= 10.5
    lb["macro"] -= 0.5
    assert not evaluate(gsm, lb, baseline)["passed"]
    with pytest.raises(ValueError):
        evaluate(gsm, dict(lb, extraction="raw"), baseline)


def test_recorded_dspark_accuracy_gate():
    from tools.evaluation.dspark_gate import evaluate

    results = Path(__file__).resolve().parents[1] / "results"
    report = json.loads((results / "0.1.32-full-accuracy.json").read_bytes())
    archive = json.loads((results / report["reference"]).read_bytes())
    assert report["reconstructed_inputs"] == archive["checks"]["inputs"]
    assert report["scoring_sha256"] == archive["checks"]["scoring_sha256"]
    audit = report["same_prefix"]
    assert set(audit) == {"S1", "S2", "S3", "S4", "S5"}
    assert all(x["positions"] > 0 and not x["mismatches"] for x in audit.values())
    candidate = report["dspark"]
    result = evaluate(candidate["gsm8k"], candidate["longbench_v1"], archive["native"])
    assert result == report["gate"] and result["passed"]

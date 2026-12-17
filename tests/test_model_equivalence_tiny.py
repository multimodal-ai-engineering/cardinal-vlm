"""Our vision encoder and LM vs. transformers' own classes, on tiny random configs.

CPU, fp32, no network, a few seconds. Weights go through model/loaders.py, so
this also tests the name tables. HF models use attn_implementation="eager",
the step-by-step path our explicit attention mirrors.
"""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, SiglipVisionConfig, SiglipVisionModel

from model.lm import LanguageModel, LMConfig
from model.loaders import copy_weights, load_lm, load_vision, vision_table
from model.vision import VisionConfig, VisionEncoder

TOL = 1e-5


def randomize(model: torch.nn.Module) -> None:
    """HF init sets LayerNorm weights to 1 and biases to 0. Random values for
    every tensor make a swapped weight/bias or a missed copy show up."""
    torch.manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.2)


def n_params(model: torch.nn.Module) -> int:
    # parameters() yields a shared (tied) tensor once, so this counts it once.
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- vision


def tiny_vision_pair():
    hf_cfg = SiglipVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=32,
        patch_size=8,
        vision_use_head=True,
        attn_implementation="eager",
    )
    hf = SiglipVisionModel(hf_cfg).eval()
    randomize(hf)
    ours = VisionEncoder(
        VisionConfig(
            image_size=32,
            patch_size=8,
            hidden_size=64,
            num_layers=2,
            num_heads=4,
            mlp_size=128,
            use_head=True,
        )
    ).eval()
    load_vision(ours, hf.state_dict())
    return hf, ours


def test_vision_matches_hf():
    hf, ours = tiny_vision_pair()
    assert n_params(ours) == n_params(hf)
    images = torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = hf(pixel_values=images)
        features = ours(images)
        pooled = ours.pool(features)
        features_sdpa = ours(images, use_sdpa=True)
    assert features.shape == (2, 16, 64)
    assert (features - ref.last_hidden_state).abs().max() < TOL
    assert (pooled - ref.pooler_output).abs().max() < TOL
    assert (features_sdpa - ref.last_hidden_state).abs().max() < TOL


def test_vision_without_head_drops_only_head_keys():
    hf, _ = tiny_vision_pair()
    ours = VisionEncoder(
        VisionConfig(
            image_size=32, patch_size=8, hidden_size=64, num_layers=2, num_heads=4, mlp_size=128
        )
    )
    report = load_vision(ours, hf.state_dict())
    assert all(not hf_name.startswith("head.") for _, hf_name, _ in report)


# ---------------------------------------------------------------- language model


def tiny_lm_pair(num_kv_heads: int):
    hf_cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=num_kv_heads,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 100000.0},
        tie_word_embeddings=True,
        attn_implementation="eager",
    )
    hf = LlamaForCausalLM(hf_cfg).eval()
    randomize(hf)
    ours = LanguageModel(
        LMConfig(
            vocab_size=128,
            hidden_size=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=num_kv_heads,
            mlp_size=96,
        )
    ).eval()
    load_lm(ours, hf.state_dict())
    return hf, ours


@pytest.mark.parametrize("num_kv_heads", [4, 2, 1], ids=["mha", "gqa", "mqa"])
def test_lm_matches_hf(num_kv_heads):
    hf, ours = tiny_lm_pair(num_kv_heads)
    assert n_params(ours) == n_params(hf)
    ids = torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        ref = hf(input_ids=ids).logits
        logits = ours(input_ids=ids)
        logits_sdpa = ours(input_ids=ids, use_sdpa=True)
        logits_embeds = ours(inputs_embeds=ours.embed(ids))
    assert (logits - ref).abs().max() < TOL
    assert (logits_sdpa - ref).abs().max() < TOL
    assert torch.equal(logits_embeds, logits)


# ---------------------------------------------------------------- loader strictness


def test_loader_fails_on_missing_unexpected_and_shape():
    hf, ours = tiny_vision_pair()
    good = {k: v for k, v in hf.state_dict().items() if not k.startswith("head.")}
    ours = VisionEncoder(
        VisionConfig(
            image_size=32, patch_size=8, hidden_size=64, num_layers=2, num_heads=4, mlp_size=128
        )
    )
    table = vision_table(ours.cfg)

    missing = dict(good)
    del missing["post_layernorm.bias"]
    with pytest.raises(KeyError, match="missing HF keys"):
        copy_weights(ours, missing, table)

    extra = dict(good, **{"encoder.layers.9.mlp.fc1.weight": torch.zeros(1)})
    with pytest.raises(KeyError, match="unexpected HF keys"):
        copy_weights(ours, extra, table)

    wrong = dict(good, **{"post_layernorm.bias": torch.zeros(65)})
    with pytest.raises(ValueError, match="post_norm.bias"):
        copy_weights(ours, wrong, table)


def test_loader_rejects_untied_lm_head():
    hf, ours = tiny_lm_pair(2)
    state = dict(hf.state_dict())
    state["lm_head.weight"] = state["lm_head.weight"] + 1
    with pytest.raises(ValueError, match="not tied"):
        load_lm(ours, state)

"""Copy pretrained Hugging Face weights into our modules. Read top to bottom.

1. Pinned revisions: the only place Track B model versions are set.
2. Reading safetensors from the local HF cache (never the network).
3. A strict copy: every one of our parameters gets exactly one HF tensor, every
   HF tensor is used, and every shape must match. Anything else raises.
4. One explicit name table per module: vision (SigLIP2), LM (SmolLM2).
   The connector has no pretrained weights; it starts random.
5. `python -m model.loaders` (or `make models`) downloads the pinned files.
   This is a setup step, outside any runtime path.

Name tables are written out as plain lists so a reader can see every mapping,
for example `blocks.3.attn.q.weight <- encoder.layers.3.self_attn.q_proj.weight`.
"""

import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from .lm import SMOLLM2_135M, SMOLLM2_360M, LanguageModel, LMConfig
from .pins import SIGLIP, SIGLIP_512, SIGLIP_BY_IMAGE_SIZE, SMOLLM2_TOKENIZER
from .vision import VisionConfig, VisionEncoder

# ---------------------------------------------------------------------------
# 1. Pinned revisions (commit hashes from the Hub API, checked 2026-11-25)
# ---------------------------------------------------------------------------

# SigLIP2: the pipeline's pin (model/pins.py), which already includes model.safetensors.
SIGLIP2_WEIGHTS = SIGLIP
# v0.3: the 512 px tower (model/pins.py says why it loads with the same table).
SIGLIP2_512_WEIGHTS = SIGLIP_512

# SmolLM2-360M: same commit as the tokenizer the pipeline packs with, so the
# token ids in packed rows mean the same thing to these weights.
SMOLLM2_360M_WEIGHTS = {
    "repo_id": SMOLLM2_TOKENIZER["repo_id"],
    "revision": SMOLLM2_TOKENIZER["revision"],
    "allow_patterns": ["config.json", "generation_config.json", "model.safetensors"],
}

# SmolLM2-135M: the fallback LM. Same tokenizer files as 360M.
SMOLLM2_135M_WEIGHTS = {
    "repo_id": "HuggingFaceTB/SmolLM2-135M",
    "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "allow_patterns": ["config.json", "generation_config.json", "model.safetensors"],
}

LM_WEIGHTS = {"360M": SMOLLM2_360M_WEIGHTS, "135M": SMOLLM2_135M_WEIGHTS}
LM_CONFIGS = {"360M": SMOLLM2_360M, "135M": SMOLLM2_135M}

# ---------------------------------------------------------------------------
# 2. Reading safetensors from the local cache
# ---------------------------------------------------------------------------


def snapshot_dir(spec: dict) -> Path:
    """Cached snapshot folder. Raises if `make models` has not run."""
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            spec["repo_id"],
            revision=spec["revision"],
            allow_patterns=spec["allow_patterns"],
            local_files_only=True,
        )
    )
    if not (path / "model.safetensors").exists():
        raise FileNotFoundError(f"{spec['repo_id']} weights missing in {path}; run `make models`")
    return path


def read_safetensors(path: Path, prefix: str = "") -> dict[str, torch.Tensor]:
    """Tensors whose name starts with `prefix`, with the prefix removed.

    The SigLIP2 file holds the text tower too; prefix="vision_model." reads only
    the vision half, which halves peak memory.
    """
    out = {}
    with safe_open(str(path), framework="pt") as f:
        for name in f.keys():  # noqa: SIM118 (safe_open is not a dict)
            if name.startswith(prefix):
                out[name[len(prefix) :]] = f.get_tensor(name)
    return out


# ---------------------------------------------------------------------------
# 3. Strict copy
# ---------------------------------------------------------------------------


def as_is(w: torch.Tensor) -> torch.Tensor:
    return w


def conv_to_linear(w: torch.Tensor) -> torch.Tensor:
    """Conv2d kernel (out, C, P, P) -> Linear weight (out, C * P * P).

    Row-major flattening gives C, P, P order, the same order patchify uses.
    """
    return w.reshape(w.shape[0], -1)


# nn.MultiheadAttention packs q, k, v into one (3 * d, ...) tensor, in that order.
def first_third(w: torch.Tensor) -> torch.Tensor:
    return w.chunk(3, dim=0)[0]


def second_third(w: torch.Tensor) -> torch.Tensor:
    return w.chunk(3, dim=0)[1]


def last_third(w: torch.Tensor) -> torch.Tensor:
    return w.chunk(3, dim=0)[2]


def copy_weights(model: nn.Module, hf: dict[str, torch.Tensor], table: list) -> list[tuple]:
    """Copy hf tensors into model following table rows (our_name, hf_name, transform).

    Fails on: our parameter not in the table, table entry not in our model, HF
    tensor missing, HF tensor left unused, or any shape mismatch. Returns
    (our_name, hf_name, shape) rows for the report.
    """
    ours = dict(model.named_parameters())
    table_ours = [row[0] for row in table]
    table_hf = {row[1] for row in table}

    not_mapped = sorted(set(ours) - set(table_ours))
    not_ours = sorted(set(table_ours) - set(ours))
    missing = sorted(table_hf - set(hf))
    unexpected = sorted(set(hf) - table_hf)
    problems = {
        "our params with no mapping": not_mapped,
        "mapped names not in our model": not_ours,
        "missing HF keys": missing,
        "unexpected HF keys": unexpected,
    }
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        raise KeyError(f"weight mapping is not one-to-one: {problems}")

    report = []
    for our_name, hf_name, transform in table:
        tensor = transform(hf[hf_name])
        param = ours[our_name]
        if tensor.shape != param.shape:
            raise ValueError(f"{our_name} {tuple(param.shape)} <- {hf_name} {tuple(tensor.shape)}")
        with torch.no_grad():
            param.copy_(tensor.to(param.dtype))
        report.append((our_name, hf_name, tuple(param.shape)))
    return report


def print_report(report: list[tuple]) -> None:
    for our_name, hf_name, shape in report:
        print(f"{our_name:40s} <- {hf_name:55s} {shape}")


# ---------------------------------------------------------------------------
# 4a. Vision: SiglipVisionModel -> VisionEncoder
# ---------------------------------------------------------------------------


def vision_table(cfg: VisionConfig) -> list:
    """HF names are relative to SiglipVisionModel; strip `vision_model.` first."""
    table = [
        ("embed.proj.weight", "embeddings.patch_embedding.weight", conv_to_linear),
        ("embed.proj.bias", "embeddings.patch_embedding.bias", as_is),
        ("embed.position", "embeddings.position_embedding.weight", as_is),
    ]
    for i in range(cfg.num_layers):
        ours, hf = f"blocks.{i}.", f"encoder.layers.{i}."
        table += [
            (ours + "norm1.weight", hf + "layer_norm1.weight", as_is),
            (ours + "norm1.bias", hf + "layer_norm1.bias", as_is),
            (ours + "attn.q.weight", hf + "self_attn.q_proj.weight", as_is),
            (ours + "attn.q.bias", hf + "self_attn.q_proj.bias", as_is),
            (ours + "attn.k.weight", hf + "self_attn.k_proj.weight", as_is),
            (ours + "attn.k.bias", hf + "self_attn.k_proj.bias", as_is),
            (ours + "attn.v.weight", hf + "self_attn.v_proj.weight", as_is),
            (ours + "attn.v.bias", hf + "self_attn.v_proj.bias", as_is),
            (ours + "attn.out.weight", hf + "self_attn.out_proj.weight", as_is),
            (ours + "attn.out.bias", hf + "self_attn.out_proj.bias", as_is),
            (ours + "norm2.weight", hf + "layer_norm2.weight", as_is),
            (ours + "norm2.bias", hf + "layer_norm2.bias", as_is),
            (ours + "mlp.fc1.weight", hf + "mlp.fc1.weight", as_is),
            (ours + "mlp.fc1.bias", hf + "mlp.fc1.bias", as_is),
            (ours + "mlp.fc2.weight", hf + "mlp.fc2.weight", as_is),
            (ours + "mlp.fc2.bias", hf + "mlp.fc2.bias", as_is),
        ]
    table += [
        ("post_norm.weight", "post_layernorm.weight", as_is),
        ("post_norm.bias", "post_layernorm.bias", as_is),
    ]
    return table


def head_table() -> list:
    return [
        ("head.probe", "head.probe", as_is),
        ("head.q.weight", "head.attention.in_proj_weight", first_third),
        ("head.q.bias", "head.attention.in_proj_bias", first_third),
        ("head.k.weight", "head.attention.in_proj_weight", second_third),
        ("head.k.bias", "head.attention.in_proj_bias", second_third),
        ("head.v.weight", "head.attention.in_proj_weight", last_third),
        ("head.v.bias", "head.attention.in_proj_bias", last_third),
        ("head.out.weight", "head.attention.out_proj.weight", as_is),
        ("head.out.bias", "head.attention.out_proj.bias", as_is),
        ("head.norm.weight", "head.layernorm.weight", as_is),
        ("head.norm.bias", "head.layernorm.bias", as_is),
        ("head.mlp.fc1.weight", "head.mlp.fc1.weight", as_is),
        ("head.mlp.fc1.bias", "head.mlp.fc1.bias", as_is),
        ("head.mlp.fc2.weight", "head.mlp.fc2.weight", as_is),
        ("head.mlp.fc2.bias", "head.mlp.fc2.bias", as_is),
    ]


def load_vision(model: VisionEncoder, hf: dict[str, torch.Tensor]) -> list[tuple]:
    """Copy SiglipVisionModel tensors into our VisionEncoder.

    Without our pooling head, HF's `head.*` tensors are dropped here on purpose,
    by name, before the strict check. Every other key must still match.
    """
    table = vision_table(model.cfg)
    if model.cfg.use_head:
        table += head_table()
    else:
        hf = {k: v for k, v in hf.items() if not k.startswith("head.")}
    return copy_weights(model, hf, table)


def pretrained_vision(
    use_head: bool = False, verbose: bool = False, image_size: int = 224
) -> VisionEncoder:
    """SigLIP2 base patch16 vision tower for `image_size` (224 or 512) from the
    local cache, fp32. The checkpoint's position table has one row per patch of
    that size, so a wrong size fails the strict shape check instead of loading."""
    model = VisionEncoder(VisionConfig(image_size=image_size, use_head=use_head))
    path = snapshot_dir(SIGLIP_BY_IMAGE_SIZE[image_size]) / "model.safetensors"
    report = load_vision(model, read_safetensors(path, prefix="vision_model."))
    if verbose:
        print_report(report)
    return model.eval()


# ---------------------------------------------------------------------------
# 4b. Language model: LlamaForCausalLM -> LanguageModel
# ---------------------------------------------------------------------------


def lm_table(cfg: LMConfig) -> list:
    table = [("embed.weight", "model.embed_tokens.weight", as_is)]
    for i in range(cfg.num_layers):
        ours, hf = f"blocks.{i}.", f"model.layers.{i}."
        table += [
            (ours + "norm1.weight", hf + "input_layernorm.weight", as_is),
            (ours + "attn.q.weight", hf + "self_attn.q_proj.weight", as_is),
            (ours + "attn.k.weight", hf + "self_attn.k_proj.weight", as_is),
            (ours + "attn.v.weight", hf + "self_attn.v_proj.weight", as_is),
            (ours + "attn.out.weight", hf + "self_attn.o_proj.weight", as_is),
            (ours + "norm2.weight", hf + "post_attention_layernorm.weight", as_is),
            (ours + "mlp.gate.weight", hf + "mlp.gate_proj.weight", as_is),
            (ours + "mlp.up.weight", hf + "mlp.up_proj.weight", as_is),
            (ours + "mlp.down.weight", hf + "mlp.down_proj.weight", as_is),
        ]
    table += [("final_norm.weight", "model.norm.weight", as_is)]
    return table


def load_lm(model: LanguageModel, hf: dict[str, torch.Tensor]) -> list[tuple]:
    """Copy LlamaForCausalLM tensors into our LanguageModel.

    Our head is tied to the embedding. If the HF tensors include
    `lm_head.weight` (a state_dict of a tied model does), it must be identical
    to the embedding; otherwise the source model is untied and loading it into
    a tied model would silently change its outputs.
    """
    if "lm_head.weight" in hf:
        if not torch.equal(hf["lm_head.weight"], hf["model.embed_tokens.weight"]):
            raise ValueError("lm_head.weight differs from embed_tokens: source is not tied")
        hf = {k: v for k, v in hf.items() if k != "lm_head.weight"}
    return copy_weights(model, hf, lm_table(model.cfg))


def pretrained_lm(size: str = "360M", verbose: bool = False) -> LanguageModel:
    """SmolLM2 from the local cache, upcast from bf16 to fp32."""
    model = LanguageModel(LM_CONFIGS[size])
    path = snapshot_dir(LM_WEIGHTS[size]) / "model.safetensors"
    report = load_lm(model, read_safetensors(path))
    if verbose:
        print_report(report)
    return model.eval()


# ---------------------------------------------------------------------------
# 5. Fetch (setup only; network)
# ---------------------------------------------------------------------------


def main() -> None:
    argparse.ArgumentParser(description="Download the pinned Track B weights.").parse_args()
    from huggingface_hub import snapshot_download

    for spec in (SIGLIP2_WEIGHTS, SIGLIP2_512_WEIGHTS, SMOLLM2_360M_WEIGHTS, SMOLLM2_135M_WEIGHTS):
        path = snapshot_download(
            spec["repo_id"], revision=spec["revision"], allow_patterns=spec["allow_patterns"]
        )
        print(f"{spec['repo_id']}@{spec['revision'][:8]} -> {path}")


if __name__ == "__main__":
    main()

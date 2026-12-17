"""Our modules vs. transformers on the real pretrained weights. Local only.

    make models                 # downloads the pinned weights (network)
    uv run pytest -q -m real    # runs these, writes runs/equivalence/real.json

fp32 on CPU. To fit in 8 GB, each test loads the HF model, keeps only its
outputs, frees it, then loads ours. Images are two license-filtered COCO train
photos from the pipeline's local sample (CC BY / CC BY-SA / no known
restrictions); the test skips if the sample is not there.
"""

import gc
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
import transformers

from model import loaders

pytestmark = pytest.mark.real

OUT = Path("runs/equivalence/real.json")
COCO_SAMPLE = Path("data/coco/train2017_sample")
SEED = 0
PROMPT = "The old lighthouse stood at the edge of the cliff, and every night its keeper"


def peak_rss_mb() -> float:
    # ru_maxrss is bytes on macOS and kilobytes on Linux. It never decreases,
    # so this is the peak of the whole pytest process up to now.
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e6


def git_commit() -> str:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout
    return head.strip() + ("-dirty" if dirty.strip() else "")


def record(key: str, result: dict) -> None:
    """Merge one test's numbers into runs/equivalence/real.json."""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data["meta"] = {
        "commit": git_commit(),
        "seed": SEED,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dtype": "float32",
        "device": "cpu",
        "attention": "ours explicit vs HF eager",
        "command": "uv run pytest -q -m real",
    }
    data[key] = {**result, "peak_rss_mb_process": round(peak_rss_mb()), "time": time.ctime()}
    OUT.write_text(json.dumps(data, indent=2) + "\n")


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def free(*objects) -> None:
    del objects
    gc.collect()


def test_siglip2_vision_real():
    from PIL import Image
    from transformers import SiglipImageProcessor, SiglipVisionModel

    files = sorted(COCO_SAMPLE.glob("*.jpg"))[:2]
    if len(files) < 2:
        pytest.skip("needs the pipeline's COCO sample (make coco ingest)")
    snapshot = loaders.snapshot_dir(loaders.SIGLIP2_WEIGHTS)
    processor = SiglipImageProcessor.from_pretrained(snapshot, local_files_only=True)
    images = [Image.open(f).convert("RGB") for f in files]
    pixels = processor(images=images, return_tensors="pt")["pixel_values"]  # (2, 3, 224, 224)

    hf = SiglipVisionModel.from_pretrained(
        snapshot, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    hf_params = n_params(hf)
    with torch.no_grad():
        ref = hf(pixel_values=pixels)
        ref_embed = hf.embeddings(pixels)
    ref_features, ref_pooled = ref.last_hidden_state, ref.pooler_output
    free(hf, ref)

    ours = loaders.pretrained_vision(use_head=True)
    with torch.no_grad():
        embed_diff = (ours.embed(pixels) - ref_embed).abs().max().item()
        features = ours(pixels)
        pooled = ours.pool(features)
    head_params = n_params(ours.head)
    feature_diff = (features - ref_features).abs().max().item()
    feature_scale = ref_features.abs().max().item()
    pooled_diff = (pooled - ref_pooled).abs().max().item()
    cosine = torch.nn.functional.cosine_similarity(pooled, ref_pooled).min().item()
    record(
        "siglip2_vision",
        {
            "repo": loaders.SIGLIP2_WEIGHTS["repo_id"],
            "revision": loaders.SIGLIP2_WEIGHTS["revision"],
            "images": [f.name for f in files],
            "params_ours_with_head": n_params(ours),
            "params_ours_patch_features_only": n_params(ours) - head_params,
            "params_hf": hf_params,
            # Linear-on-patchify vs HF's Conv2d: same math, different summation
            # order. Blocks after it are bit-identical; the gap grows only because
            # the residual stream reaches values near 700 (see model/vision.py).
            "max_abs_diff_patch_embedding": embed_diff,
            "max_abs_diff_patch_features": feature_diff,
            "mean_abs_diff_patch_features": (features - ref_features).abs().mean().item(),
            "max_abs_diff_pooled": pooled_diff,
            "min_cosine_pooled": cosine,
            "feature_abs_max": feature_scale,
        },
    )
    free(ours)
    # Relative to the feature scale: an absolute 1e-5 is below fp32 resolution
    # for values around 30.
    assert feature_diff / feature_scale < 1e-4 and pooled_diff < 1e-4


@pytest.mark.parametrize("size", ["360M", "135M"])
def test_smollm2_real(size):
    from transformers import AutoTokenizer, LlamaForCausalLM

    spec = loaders.LM_WEIGHTS[size]
    tokenizer = AutoTokenizer.from_pretrained(
        loaders.snapshot_dir(loaders.SMOLLM2_360M_WEIGHTS), local_files_only=True
    )
    ids = tokenizer(PROMPT, return_tensors="pt")["input_ids"]  # (1, T)

    hf = LlamaForCausalLM.from_pretrained(
        loaders.snapshot_dir(spec),
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    hf_params = n_params(hf)
    with torch.no_grad():
        ref = hf(input_ids=ids).logits
    free(hf)

    ours = loaders.pretrained_lm(size)
    with torch.no_grad():
        logits = ours(input_ids=ids)
    diff = (logits - ref).abs().max().item()
    agree = (logits.argmax(-1) == ref.argmax(-1)).float().mean().item()
    record(
        f"smollm2_{size}",
        {
            "repo": spec["repo_id"],
            "revision": spec["revision"],
            "prompt": PROMPT,
            "prompt_tokens": ids.shape[1],
            "params_ours": n_params(ours),
            "params_hf": hf_params,
            "max_abs_diff_logits": diff,
            "logit_abs_max": ref.abs().max().item(),
            "argmax_agreement": agree,
        },
    )
    free(ours)
    assert diff < 1e-3 and agree == 1.0

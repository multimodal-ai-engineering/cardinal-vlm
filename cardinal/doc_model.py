"""The Track B model at runtime: load it from the local folder, build its inputs, decode.

Used by `cardinal read` and `cardinal ask` (cardinal/read.py). Read top to bottom.

1. Files. The model folder is <data root>/models/track-b/ (cardinal/paths.py).
   It holds checkpoint.pt (as train/train.py saves it) and the SmolLM2
   tokenizer files. Nothing is downloaded here: when the folder is incomplete,
   `missing_model_message` says how to fill it.
2. Image inputs. `image_inputs` is the one function that knows how an image
   becomes placeholders and pixels. With `pack.tiling` in the checkpoint's
   config it tiles the image as training did (model/tiling.py: up to 3 x 3
   tiles of 224 plus a global view for v0.2, up to 9 tiles of 512 in any shape
   for v0.3); without it, one view, the stage-2 input. View size, tokens per
   view and the grid rule all come from the checkpoint's config.
3. Decoding. Greedy, batch size 1, with a key/value cache, so each new token
   costs one token's forward instead of the whole prompt's. On an 8 GB laptop
   that is the difference between seconds and minutes for a long document.

The prompt format is the training one (pipeline/pack.py):
    [image part] Question: <question>\\nAnswer: <answer>\\n
Answers end at the newline, which training scores, or at <eos>.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cardinal import paths

CHECKPOINT = "checkpoint.pt"
# The published model (scripts/export_hf.py): the same weights as safetensors,
# and the training config beside them. `cardinal setup` downloads these.
SAFETENSORS, CARDINAL_CONFIG = "model.safetensors", "cardinal_config.json"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
# max_position_embeddings in HuggingFaceTB/SmolLM2-360M config.json at the pinned
# revision f8027fd0 (model/loaders.py). Prompt plus answer must fit in it.
CONTEXT_LENGTH = 8192


# ---------------------------------------------------------------------------
# 1. Files
# ---------------------------------------------------------------------------


def model_dir() -> Path:
    return paths.models_dir() / "track-b"


def weight_files(folder: Path) -> tuple[str, ...]:
    """checkpoint.pt when it is there (a training run), else the published files."""
    if (folder / CHECKPOINT).exists() or not (folder / SAFETENSORS).exists():
        return (CHECKPOINT,)
    return (SAFETENSORS, CARDINAL_CONFIG)


def missing_files(folder: Path) -> list[str]:
    names = (*weight_files(folder), *TOKENIZER_FILES)
    return [name for name in names if not (folder / name).exists()]


def read_weights(folder: Path) -> tuple[dict, dict]:
    """(state dict, training config) from either format. The safetensors keys
    are the checkpoint keys unchanged (scripts/export_hf.py)."""
    import json

    if weight_files(folder) == (CHECKPOINT,):
        # weights_only: a checkpoint is tensors and a plain config dict. Refusing
        # other pickled objects means a swapped file cannot run code.
        state = torch.load(folder / CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
        return state["model"], state["config"]
    from safetensors.torch import load_file

    return load_file(folder / SAFETENSORS), json.loads((folder / CARDINAL_CONFIG).read_text())


def missing_model_message(folder: Path) -> str:
    missing = ", ".join(missing_files(folder))
    return f"""No Track B model in {folder} (missing: {missing}).
Cardinal does not download models at runtime. To get the published model, run once:
  cardinal setup
To use your own training run instead:
  mkdir -p {folder}
  uv run modal volume get cardinal-data runs/train/<run_id>/checkpoint.pt {folder}/{CHECKPOINT}
  uv run python -c "from pipeline import pack; pack.load_tokenizer().save_pretrained('{folder}')"
  uv run python -c "from cardinal import doc_model; doc_model.save_half(doc_model.Path('{folder}/{CHECKPOINT}'))"
The last line is optional: it halves the file and the load time.
Or point at another folder with --model."""


@dataclass
class LoadedModel:
    vlm: torch.nn.Module
    tokenizer: object
    cfg: dict
    device: torch.device
    # Image vectors by pixel hash, for `cardinal read --chat`: the pages stay the
    # same between questions, and the vision encoder is ~70% of an answer's time.
    # None (no cache) everywhere else, so captioning a library holds nothing.
    image_cache: dict | None = None

    def encode(self, text: str) -> list[int]:
        # No <bos>: training rows are built the same way (pipeline/pack.py:encode).
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_vlm(cfg: dict, vocab_size: int):
    """The VLM with the sizes in a checkpoint's config (train/train.py:build_model,
    without the training-only init paths)."""
    from cardinal.vlm_code import lm, vision, vlm

    m = cfg["model"]
    return vlm.VLM(
        vision.VisionConfig(**m["vision"]),
        lm.LMConfig(vocab_size=vocab_size, **m["lm"]),
        connector_scale=m["pixel_shuffle"],
    )


def load(folder: Path, device: torch.device) -> LoadedModel:
    from transformers import AutoTokenizer

    # mmap (or safetensors), a model built on the meta device and assign=True:
    # the weights are read from the file once, with no random init and no second
    # copy. On an 8 GB laptop the plain path took ~50 s (swapping); this one ~4 s.
    weights, cfg = read_weights(folder)
    vocab_size = weights["lm.embed.weight"].shape[0]
    with torch.device("meta"):
        vlm = build_vlm(cfg, vocab_size)
    vlm.load_state_dict(weights, assign=True)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    vlm = vlm.to(device=device, dtype=run_dtype(device)).eval()
    return LoadedModel(vlm, tokenizer, cfg, device)


def run_dtype(device: torch.device) -> torch.dtype:
    """bf16 on a GPU (Apple or NVIDIA), float32 on CPU.

    Training ran in bf16 autocast, so bf16 weights give the same answers. On an
    M3 they halve the time per answer (2.2 s to 1.2 s on a 5-view page). CPUs
    without bf16 kernels are slower in it, so the CPU path stays float32.
    """
    return torch.float32 if device.type == "cpu" else torch.bfloat16


def save_half(path: Path) -> None:
    """Rewrite a checkpoint with bf16 weights: half the file, half the load time.

    Training saves float32. Loading converts back to float32 on CPU (run_dtype),
    so a bf16 file works on every device.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    state["model"] = {k: v.to(torch.bfloat16) if v.is_floating_point() else v
                      for k, v in state["model"].items()}
    tmp = Path(path).with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 2. Image inputs: the only place that knows about tiling
# ---------------------------------------------------------------------------


def image_inputs(model: LoadedModel, image, tile: bool = True) -> tuple[list[int], torch.Tensor]:
    """(ids, views) for one PIL image: marker and placeholder ids, and (V, 3, S, S)
    pixels in [-1, 1], the scaling train.to_model_inputs uses.

    A 1 x 1 grid is one squashed view (224 or 512) and no markers: the stage-1/2 input.
    tile=False forces it. Training tiles only document sources (pack.tiling.sources);
    photos are always one view, so captions must not tile them.
    """
    from cardinal.vlm_code import tiling

    pcfg, size = model.cfg["pack"], model.cfg["load"]["image_size"]
    tcfg = pcfg.get("tiling")
    grid = (1, 1)
    if tcfg and tile:
        grid = tiling.grid_for(image.width, image.height, tcfg)
    ids, _ = tiling.image_token_ids(
        grid, model.encode, pcfg["image_tokens"], pcfg.get("image_token_id", -200)
    )
    views = np.stack([np.asarray(v, dtype=np.uint8) for v in tiling.cut_views(image, grid, size)])
    pixels = torch.from_numpy(views).permute(0, 3, 1, 2).float()  # (V, 3, S, S)
    return ids, pixels / 127.5 - 1.0


# ---------------------------------------------------------------------------
# 3. Greedy decoding with a key/value cache
# ---------------------------------------------------------------------------


def prompt_embeds(model: LoadedModel, ids: list[int], pixels: torch.Tensor | None):
    """(1, T, D) input embeddings: text tokens, with image vectors spliced into
    the placeholders when there are pixels."""
    from cardinal import vlm_code

    IMAGE_TOKEN_ID, splice_images = vlm_code.vlm.IMAGE_TOKEN_ID, vlm_code.vlm.splice_images

    vlm, device = model.vlm, model.device
    input_ids = torch.tensor([ids], device=device)
    text = vlm.lm.embed(input_ids.masked_fill(input_ids == IMAGE_TOKEN_ID, 0))
    if pixels is None:
        return text
    return splice_images(text, input_ids, image_vectors(model, pixels, text.dtype))


def image_vectors(model: LoadedModel, pixels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The vision encoder and connector output for (V, 3, S, S) pixels, cached when enabled."""
    import hashlib

    key = None
    if model.image_cache is not None:
        key = hashlib.blake2b(pixels.numpy().tobytes(), digest_size=16).hexdigest()
        if key in model.image_cache:
            return model.image_cache[key]
    pixels = pixels.to(device=model.device, dtype=dtype)  # match the weights (run_dtype)
    vectors = model.vlm.embed_images(pixels, use_sdpa=True)
    if key is not None:
        model.image_cache[key] = vectors
    return vectors


def cached_forward(lm, x, start: int, cache: list):
    """Run the LM's blocks on new positions start..start+T-1; return the last one's logits.

    The same steps as model/lm.py (DecoderBlock, LMAttention), except that each
    layer's keys and values are kept in `cache` and reused: a new token attends
    to every earlier position without recomputing it. The prefill (start 0)
    is causal; a single new token may see the whole cache, so it needs no mask.
    """
    from cardinal import vlm_code

    merge_heads, split_heads = vlm_code.attention.merge_heads, vlm_code.attention.split_heads
    apply_rope, repeat_kv = vlm_code.lm.apply_rope, vlm_code.lm.repeat_kv
    rope_cos_sin = vlm_code.lm.rope_cos_sin

    cfg = lm.cfg
    T = x.shape[1]
    positions = torch.arange(start, start + T, device=x.device)[None]
    cos, sin = rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    for i, block in enumerate(lm.blocks):
        attn, h = block.attn, block.norm1(x)
        q = split_heads(attn.q(h), cfg.num_heads)  # (1, 15, T, 64)
        k = split_heads(attn.k(h), cfg.num_kv_heads)  # (1, 5, T, 64)
        v = split_heads(attn.v(h), cfg.num_kv_heads)
        if cfg.use_rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache[i] is not None:
            k = torch.cat([cache[i][0], k], dim=2)
            v = torch.cat([cache[i][1], v], dim=2)
        cache[i] = (k, v)  # cached before repeat_kv: GQA keeps the cache 3x smaller
        n_rep = cfg.num_heads // cfg.num_kv_heads
        out = torch.nn.functional.scaled_dot_product_attention(
            q, repeat_kv(k, n_rep), repeat_kv(v, n_rep), is_causal=start == 0 and T > 1
        )
        x = x + attn.out(merge_heads(out))
        x = x + block.mlp(block.norm2(x))
    # Only the last position picks the next token. Scoring all T positions
    # against the 49k-word vocabulary cost ~27 ms per prompt on an M3, unused.
    return lm.final_norm(x[:, -1:]) @ lm.embed.weight.T


@torch.inference_mode()
def generate(
    model: LoadedModel, ids: list[int], pixels: torch.Tensor | None, max_new: int,
    on_token=None,
) -> list[int]:
    """Greedy continuation of a prompt; stops at <eos> or the newline that ends an answer.

    on_token, if given, is called with the ids so far after each new token, so
    the command line can print the answer as it is written (read.streamer).
    """
    lm, tok = model.vlm.lm, model.tokenizer
    stop = {tok.eos_token_id, *model.encode("\n")}
    cache: list = [None] * len(lm.blocks)
    logits = cached_forward(lm, prompt_embeds(model, ids, pixels), 0, cache)
    out: list[int] = []
    position = len(ids)
    for _ in range(max_new):
        next_id = int(logits[0, -1].argmax())
        if next_id in stop:
            break
        out.append(next_id)
        if on_token is not None:
            on_token(out)
        next_embed = lm.embed(torch.tensor([[next_id]], device=model.device))
        logits = cached_forward(lm, next_embed, position, cache)
        position += 1
    return out

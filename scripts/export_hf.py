"""Export a Track B checkpoint to a folder that Hugging Face transformers can load.

    uv run python scripts/export_hf.py CHECKPOINT_FOLDER OUT_FOLDER

CHECKPOINT_FOLDER holds checkpoint.pt (as train/train.py saves it) and the
SmolLM2 tokenizer files, like ~/.cardinal/models/track-b/. OUT_FOLDER gets:

    model.safetensors          the weights in bf16, names as in the checkpoint
    config.json                CardinalConfig, with auto_map for the Auto classes
    generation_config.json     greedy, stops at <eos> or the newline that ends an answer
    processor_config.json      view size, tokens per view, tiling rule
    cardinal_config.json       the training config, for the `cardinal` command
    tokenizer.json, tokenizer_config.json
    *.py                       hf/*.py plus the model files they import

Then, without the cardinal package:

    model = AutoModelForCausalLM.from_pretrained(OUT_FOLDER, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(OUT_FOLDER, trust_remote_code=True)

Nothing is uploaded and no model card is written.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
# The Hugging Face wrapper files, and the repo model files they import with
# relative imports. Copying model/ files keeps one source for the model code,
# the same idea as the wheel's cardinal/_vlm (cardinal/vlm_code.py).
HF_FILES = ["configuration_cardinal.py", "modeling_cardinal.py", "processing_cardinal.py"]
MODEL_FILES = ["attention.py", "vision.py", "connector.py", "lm.py", "vlm.py", "tiling.py"]

# Module.Class for each Auto class. AutoModelForImageTextToText is the
# transformers category for models that read images and write text (LLaVA,
# SmolVLM); AutoModelForCausalLM is listed too so the shorter, common call works.
MODEL_CLASS = "modeling_cardinal.CardinalForConditionalGeneration"
AUTO_MAP = {
    "AutoConfig": "configuration_cardinal.CardinalConfig",
    "AutoModelForImageTextToText": MODEL_CLASS,
    "AutoModelForCausalLM": MODEL_CLASS,
}


def copy_code(out: Path) -> None:
    for name in HF_FILES:
        shutil.copy2(ROOT / "hf" / name, out / name)
    for name in MODEL_FILES:
        shutil.copy2(ROOT / "model" / name, out / name)


def model_config(cfg: dict, vocab_size: int) -> dict:
    """config.json from a checkpoint's config (the `model` and `pack` blocks)."""
    m, lm = cfg["model"], cfg["model"]["lm"]
    return {
        "architectures": ["CardinalForConditionalGeneration"],
        "auto_map": AUTO_MAP,
        "model_type": "cardinal_vlm",
        "dtype": "bfloat16",
        "transformers_version": transformers.__version__,
        "vision": m["vision"],
        "pixel_shuffle": m["pixel_shuffle"],
        "vocab_size": vocab_size,
        "hidden_size": lm["hidden_size"],
        "num_hidden_layers": lm["num_layers"],
        "num_attention_heads": lm["num_heads"],
        "num_key_value_heads": lm["num_kv_heads"],
        "intermediate_size": lm["mlp_size"],
        "rms_norm_eps": lm.get("rms_norm_eps", 1e-5),
        "rope_theta": lm.get("rope_theta", 100000.0),
        "image_token_id": cfg["pack"].get("image_token_id", -200),
        "tie_word_embeddings": False,
        "use_cache": True,
    }


def processor_config(cfg: dict) -> dict:
    pack = cfg["pack"]
    return {
        "processor_class": "CardinalProcessor",
        "auto_map": {"AutoProcessor": "processing_cardinal.CardinalProcessor"},
        "image_size": cfg["load"]["image_size"],
        "image_tokens": pack["image_tokens"],
        "image_token_id": pack.get("image_token_id", -200),
        # The grid rule only; `sources` lists training datasets, not settings.
        "tiling": {k: v for k, v in pack["tiling"].items() if k != "sources"}
        if pack.get("tiling")
        else None,
        "tile": True,
    }


def generation_config(tokenizer) -> dict:
    newline = tokenizer("\n", add_special_tokens=False)["input_ids"]
    return {
        "do_sample": False,
        # An answer ends at the newline training scored, or at <eos>.
        "eos_token_id": [tokenizer.eos_token_id, *newline],
        "pad_token_id": tokenizer.eos_token_id,
        "max_new_tokens": 64,
        "transformers_version": transformers.__version__,
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def export(checkpoint_folder: Path, out: Path) -> None:
    state = torch.load(checkpoint_folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    weights = {
        k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous()
        for k, v in state["model"].items()
    }
    vocab_size = weights["lm.embed.weight"].shape[0]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_folder, local_files_only=True)

    out.mkdir(parents=True, exist_ok=True)
    copy_code(out)
    save_file(weights, out / "model.safetensors", metadata={"format": "pt"})
    # save_file can leave the file readable by its owner only (mode 600);
    # an exported folder is meant to be shared and uploaded.
    (out / "model.safetensors").chmod(0o644)
    write_json(out / "config.json", model_config(state["config"], vocab_size))
    write_json(out / "generation_config.json", generation_config(tokenizer))
    write_json(out / "processor_config.json", processor_config(state["config"]))
    # The training config, so the `cardinal` command can run this folder as it
    # runs a checkpoint.pt (cardinal/doc_model.py: read_weights).
    write_json(out / "cardinal_config.json", state["config"])
    tokenizer.save_pretrained(out)
    # Loading with local_files_only=True leaves these two keys in the saved
    # config. They describe how this copy was loaded, not the tokenizer.
    tokenizer_config = json.loads((out / "tokenizer_config.json").read_text())
    for key in ("is_local", "local_files_only"):
        tokenizer_config.pop(key, None)
    write_json(out / "tokenizer_config.json", tokenizer_config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint_folder", type=Path)
    parser.add_argument("out_folder", type=Path)
    args = parser.parse_args()
    export(args.checkpoint_folder, args.out_folder)
    print(f"wrote {args.out_folder}")


if __name__ == "__main__":
    main()

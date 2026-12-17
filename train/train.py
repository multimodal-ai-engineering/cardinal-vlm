"""One trainer for Track A and Track B. Read top to bottom.

    uv run python -m train.train --config configs/track_a.yaml
    uv run python -m train.train --config configs/track_a.yaml --steps 50 --wandb

1. Config and run folder: runs/<run_id>/ gets config.yaml and meta.json
   (git commit, dirty flag, seed, device, precision, data versions).
2. Data: the packed Lance tag from pipeline stage 7, read by the stage 8
   loader (pipeline/load.py). Nothing here reads images any other way.
3. Model: model/vlm.py with the sizes in the config. Track A starts from
   random weights; Track B stage 1 (`init: pretrained`) loads SigLIP2 and
   SmolLM2; stages 2 and 3 (`init: checkpoint`) load the previous stage's
   checkpoint. Stage 3 rows may hold tiled images (several views per image)
   and text-only samples; the loader and model/vlm.py handle both.
4. Loop: AdamW, linear warmup then cosine decay, gradient clipping, the
   answer-only loss from model/vlm.py, the block-diagonal mask for packed rows.
   `steps: epoch` sets the step count from the row count of a packed tag, so
   every stage-1 variant gets the same token budget (RESULTS.md pre-registration).
5. Logs: one JSON line per `log_every` steps in metrics.jsonl. W&B only with
   --wandb. A resumable checkpoint every `checkpoint_every` steps (Modal can
   preempt a GPU container and restart it on the same run id), and the final
   checkpoint at the end.

Precision. `precision: auto` picks:
- CUDA: bf16 autocast if the GPU runs bf16 natively (Ampere and newer).
  `torch.cuda.is_bf16_supported()` returns True on a T4 too, because it counts
  emulation by default; `including_emulation=False` asks about hardware.
  A T4 therefore trains in fp32.
- MPS: fp32. bf16 autocast runs on MPS in torch 2.15, but on the M3 with the
  Track A model it was not faster (1781 vs 1719 ms for a 32 x 512 step), so it
  only adds rounding. `precision: bf16` turns it on anyway.
- CPU: fp32.
"""

import argparse
import contextlib
import json
import math
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import lance
import numpy as np
import torch
import yaml
from torch import nn

from model.lm import LMConfig, packed_mask_and_positions
from model.vision import VisionConfig
from model.vlm import VLM
from pipeline import load as pipeline_load
from pipeline import pack
from pipeline.common import git_commit, load_config

# ---------------------------------------------------------------------------
# 1. Config, device, run folder
# ---------------------------------------------------------------------------


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_precision(name: str, device: torch.device) -> torch.dtype | None:
    """The autocast dtype, or None for plain fp32. See the module docstring."""
    if name == "fp32":
        return None
    if name == "bf16":
        return torch.bfloat16
    assert name == "auto", f"unknown precision {name!r}"
    if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return None


def git_dirty() -> bool:
    """True if the working tree has uncommitted changes: the commit alone does not
    reproduce the run."""
    # Remote runs (Modal) have no .git; the launcher passes `<commit>-dirty` in.
    if os.environ.get("CARDINAL_COMMIT"):
        return os.environ["CARDINAL_COMMIT"].endswith("-dirty")
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=False
        )
        return bool(out.stdout.strip())
    except FileNotFoundError:
        return True


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_run_dir(cfg: dict, run_id: str | None) -> Path:
    """A new run folder, or the existing one if it holds a resume checkpoint."""
    run_id = run_id or f"{cfg['run_name']}-{time.strftime('%Y%m%d-%H%M%S')}-s{cfg['train']['seed']}"
    run_dir = Path(cfg.get("runs_root", "runs")) / run_id
    if (run_dir / "checkpoint.pt").exists():
        raise FileExistsError(f"{run_dir} already holds a finished run")
    if (run_dir / RESUME_FILE).exists():
        return run_dir  # a restarted container picks up where it stopped
    # A restart before the first resume checkpoint starts over in the same folder.
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.jsonl").unlink(missing_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return run_dir


def resolve_steps(cfg: dict) -> dict:
    """Turn `steps: epoch` and `warmup_ratio` into numbers, and say where they came from.

    The pre-registration fixes the stage-1 token budget at one epoch of
    packed_v_dedup_filter_mix for every variant, so the count is read from
    that tag (`epoch_of`), not from the variant being trained. Returns the
    facts for meta.json.
    """
    tcfg = cfg["train"]
    facts = {}
    if tcfg.get("epoch_of"):
        tag = tcfg["epoch_of"]
        rows = lance.dataset(cfg["pack"]["packed_uri"], version=tag).count_rows()
        epoch_steps = math.ceil(rows * tcfg.get("epochs", 1) / tcfg["batch_size"])
        facts = {"epoch_of": tag, "epoch_of_rows": rows, "epoch_steps": epoch_steps}
        if tcfg["steps"] == "epoch":
            tcfg["steps"] = epoch_steps
    assert isinstance(tcfg["steps"], int), "train.steps must be a number or `epoch` with epoch_of"
    if "warmup_ratio" in tcfg:
        tcfg["warmup_steps"] = max(1, round(tcfg["warmup_ratio"] * tcfg["steps"]))
    return facts | {"steps": tcfg["steps"], "warmup_steps": tcfg["warmup_steps"]}


# ---------------------------------------------------------------------------
# 2. Data
# ---------------------------------------------------------------------------


def packed_dataset(cfg: dict) -> pipeline_load.PackedLanceDataset:
    return pipeline_load.PackedLanceDataset(
        cfg["pack"]["packed_uri"],
        f"packed_{cfg['train']['variant']}",
        cfg["images_uri"],
        cfg["load"]["image_size"],
    )


def batches(dataset, batch_size: int, seed: int, num_workers: int):
    """Endless batches: a new shuffled epoch each time the last one ends."""
    epoch = 0
    while True:
        yield from pipeline_load.make_loader(dataset, batch_size, seed + epoch, num_workers)
        epoch += 1


def to_model_inputs(batch: dict, device: torch.device) -> dict:
    """Loader batch -> tensors on the device, images scaled to [-1, 1].

    SigLIP normalizes with mean 0.5 and std 0.5 per channel, i.e. x / 127.5 - 1.
    Track A uses the same scaling so both tracks share this function.
    """
    seq_len = batch["input_ids"].shape[1]
    mask, positions = packed_mask_and_positions(batch["sample_starts"], seq_len)
    return {
        "input_ids": batch["input_ids"].to(device),
        "images": (batch["images"].float() / 127.5 - 1.0).to(device),
        "loss_mask": batch["loss_mask"].to(device),
        "mask": mask.to(device),
        "position_ids": positions.to(device),
    }


# ---------------------------------------------------------------------------
# 3. Model
# ---------------------------------------------------------------------------


def init_weights(model: nn.Module, std: float = 0.02) -> None:
    """Small normal init for every Linear, Embedding and position table.

    PyTorch's nn.Embedding default is N(0, 1). With a tied head that gives
    logits with a std near 16 at step 0 and a first loss near 17 instead of
    ln(vocab) = 4.5. 0.02 is the `initializer_range` of Llama and SigLIP configs.
    """
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=std)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
    # The vision position table is a bare Parameter, not inside a Linear or
    # Embedding. Only a whole VLM has one; Track B inits just the connector.
    if isinstance(model, VLM):
        nn.init.normal_(model.vision.embed.position, std=std)


def build_model(cfg: dict, vocab_size: int) -> VLM:
    m = cfg["model"]
    vision_cfg = VisionConfig(**m["vision"])
    lm_cfg = LMConfig(vocab_size=vocab_size, **m["lm"])
    model = VLM(
        vision_cfg,
        lm_cfg,
        train_vision=m["trainable"]["vision"],
        train_connector=m["trainable"]["connector"],
        train_lm=m["trainable"]["lm"],
        connector_scale=m["pixel_shuffle"],
        vision_top_layers=m["trainable"].get("vision_top_layers", 0),
    )
    model.lm.gradient_checkpointing = m.get("gradient_checkpointing", False)
    model.vision.gradient_checkpointing = m.get("vision_gradient_checkpointing", False)
    if m["init"] == "scratch":
        init_weights(model)
    elif m["init"] == "pretrained":
        # Track B stage 1. Imported here so Track A never touches the HF cache.
        from model.loaders import pretrained_lm, pretrained_vision

        init_weights(model.connector)
        vision = pretrained_vision(image_size=vision_cfg.image_size)  # 224 or 512 tower
        model.vision.load_state_dict(vision.state_dict())
        model.lm.load_state_dict(pretrained_lm(m["lm_size"]).state_dict())
    elif m["init"] == "checkpoint":
        # Track B stages 2 and 3: vision, connector and LM all come from the
        # previous stage.
        state = torch.load(m["init_from"], map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
    else:
        raise ValueError(f"unknown model.init {m['init']!r}")
    return model


def check_image_tokens(cfg: dict) -> None:
    """The packed rows must hold as many placeholders per image as the connector
    outputs, and the loader must cut views of the size the encoder takes."""
    v = cfg["model"]["vision"]
    side = v["image_size"] // v["patch_size"]
    scale = cfg["model"]["pixel_shuffle"]
    assert side % scale == 0, f"pixel_shuffle {scale} does not divide the {side} x {side} grid"
    expected = side**2 // scale**2
    assert cfg["pack"]["image_tokens"] == expected, (
        f"pack.image_tokens is {cfg['pack']['image_tokens']}, the model makes {expected}"
    )
    assert cfg["load"]["image_size"] == v["image_size"], (
        "load.image_size != model.vision.image_size"
    )
    tiling = cfg["pack"].get("tiling")
    if tiling:
        assert tiling["tile_size"] == v["image_size"], "tile_size != model.vision.image_size"


def check_tiling(cfg: dict, dataset) -> None:
    """A tiling config needs a packed tag written with tiling (pack.py adds the
    grid columns). Otherwise eval would tile while training never did."""
    if cfg["pack"].get("tiling"):
        assert "tile_rows" in dataset.columns, (
            "pack.tiling is set but the packed tag has no tile grid: repack with tiling"
        )


# ---------------------------------------------------------------------------
# 4. Optimizer and schedule
# ---------------------------------------------------------------------------


def make_optimizer(model: nn.Module, tcfg: dict, vision_lr_scale: float = 1.0):
    """Weight decay on matrices only. Decaying norm gains and biases pulls them
    toward 0, which is not a sensible prior for a scale of 1.

    Trainable vision parameters (the top encoder blocks, model/vlm.py:freeze)
    get their own groups at `vision_lr_scale` x the schedule's lr. Why lower:
    the encoder is pretrained on far more images than we have, and the
    connector and LM above it are already adapted to its features; a full-lr
    step would move them faster than the layers above can follow. Each group
    stores its `lr_scale`; the loop sets lr = schedule x lr_scale.
    """
    vision = {id(p) for p in model.vision.parameters()} if hasattr(model, "vision") else set()
    groups = []
    for is_vision, scale in ((False, 1.0), (True, vision_lr_scale)):
        params = [p for p in model.parameters()
                  if p.requires_grad and (id(p) in vision) == is_vision]  # fmt: skip
        matrices = [p for p in params if p.dim() >= 2]
        vectors = [p for p in params if p.dim() < 2]
        if matrices:
            groups.append(
                {"params": matrices, "weight_decay": tcfg["weight_decay"], "lr_scale": scale}
            )
        if vectors:
            groups.append({"params": vectors, "weight_decay": 0.0, "lr_scale": scale})
    return torch.optim.AdamW(groups, lr=tcfg["lr"], betas=tuple(tcfg["betas"]))


def set_lr(optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)


def lr_at(step: int, tcfg: dict) -> float:
    """Linear warmup to lr, then cosine decay to min_lr at the last step."""
    lr, min_lr, warmup, total = tcfg["lr"], tcfg["min_lr"], tcfg["warmup_steps"], tcfg["steps"]
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + (lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# 5. Logging
# ---------------------------------------------------------------------------


class Logger:
    """JSONL to runs/<run_id>/metrics.jsonl; W&B as well if asked for."""

    def __init__(self, run_dir: Path, cfg: dict, use_wandb: bool):
        self.path = run_dir / "metrics.jsonl"
        self.wandb = None
        if use_wandb:
            import wandb  # optional, not a pinned dependency: `uv pip install wandb`

            self.wandb = wandb.init(project="cardinal", name=run_dir.name, config=cfg)

    def log(self, record: dict) -> None:
        with open(self.path, "a") as f:  # one line per call, so a crash loses nothing
            f.write(json.dumps(record) + "\n")
        if self.wandb:
            self.wandb.log(record, step=record["step"])

    def close(self) -> None:
        if self.wandb:
            self.wandb.finish()


def write_meta(run_dir: Path, cfg: dict, dataset, model, device, dtype, **extra) -> dict:
    meta = {
        "run_id": run_dir.name,
        "commit": git_commit(),
        "git_dirty": git_dirty(),
        "seed": cfg["train"]["seed"],
        "config_file": cfg.get("config_file"),
        "device": str(device),
        "precision": "bf16 autocast" if dtype else "fp32",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}",
        "params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "packed_uri": cfg["pack"]["packed_uri"],
        "packed_tag": f"packed_{cfg['train']['variant']}",
        "packed_version": dataset.packed.version,
        "packed_rows": len(dataset),
        "images_version": dataset.images.version,
        **extra,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


RESUME_FILE = "resume.pt"


def save_resume(run_dir: Path, model: nn.Module, optimizer, step: int) -> None:
    """Model, optimizer and step, written to a temp file and renamed, so a
    preemption during the write never leaves a half-written checkpoint."""
    tmp = run_dir / (RESUME_FILE + ".tmp")
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, tmp
    )
    tmp.rename(run_dir / RESUME_FILE)


def load_resume(run_dir: Path, model: nn.Module, optimizer) -> int:
    """The step to continue from: 0 for a fresh run."""
    path = run_dir / RESUME_FILE
    if not path.exists():
        return 0
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return state["step"]


def save_checkpoint(run_dir: Path, model: nn.Module, cfg: dict, tokenizer, step: int) -> Path:
    path = run_dir / "checkpoint.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg,
            "vocab": getattr(tokenizer, "vocab", None),  # Track A: the word list
            "step": step,
        },
        path,
    )
    return path


# ---------------------------------------------------------------------------
# 6. The loop
# ---------------------------------------------------------------------------


def train(cfg: dict, run_id: str | None = None, use_wandb: bool = False) -> Path:
    tcfg = cfg["train"]
    check_image_tokens(cfg)
    seed_everything(tcfg["seed"])
    device = pick_device(tcfg["device"])
    dtype = pick_precision(tcfg["precision"], device)

    step_facts = resolve_steps(cfg)
    if tcfg["num_workers"] > 0:
        # Fresh worker processes instead of fork: Lance runs its own threads,
        # and forking a process with live threads (or a CUDA context) can hang.
        torch.multiprocessing.set_start_method("spawn", force=True)

    tokenizer = pack.load_tokenizer(cfg["pack"].get("tokenizer", "smollm2"))
    vocab_size = getattr(tokenizer, "vocab_size", None) or len(tokenizer)
    dataset = packed_dataset(cfg)
    check_tiling(cfg, dataset)
    model = build_model(cfg, vocab_size).to(device)
    optimizer = make_optimizer(model, tcfg, cfg["model"]["trainable"].get("vision_lr_scale", 1.0))

    run_dir = make_run_dir(cfg, run_id)
    start_step = load_resume(run_dir, model, optimizer)
    extra = {**step_facts, "variant": tcfg["variant"]}
    if start_step:
        extra["resumed_from_step"] = start_step
    meta = write_meta(run_dir, cfg, dataset, model, device, dtype, **extra)
    logger = Logger(run_dir, cfg, use_wandb)
    print(
        f"run {run_dir.name}: {meta['params'] / 1e6:.2f}M params "
        f"({meta['trainable_params'] / 1e6:.2f}M trainable) on {device} "
        f"({meta['precision']}), {len(dataset)} packed rows, {tcfg['steps']} steps"
        + (f", resuming at step {start_step}" if start_step else "")
    )

    # After a restart the data order is a new shuffle (seed + start_step), not
    # the exact continuation; meta.json records `resumed_from_step`.
    data = batches(dataset, tcfg["batch_size"], tcfg["seed"] + start_step, tcfg["num_workers"])
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    start = last_time = time.time()
    tokens = images = samples = window_steps = answer_tokens = 0
    data_wait = 0.0
    model.train()
    for step in range(start_step, tcfg["steps"]):
        lr = lr_at(step, tcfg)
        set_lr(optimizer, lr)

        t_data = time.time()
        batch = next(data)
        inputs = to_model_inputs(batch, device)
        data_wait += time.time() - t_data  # high when the loader, not the GPU, sets the pace
        autocast = torch.autocast(device.type, dtype=dtype) if dtype else contextlib.nullcontext()
        with autocast:
            _, loss = model(**inputs, use_sdpa=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # Every position costs compute, padding included; pack's stats.json has the fill.
        tokens += inputs["input_ids"].numel()
        images += inputs["images"].shape[0]  # encoder views: a tiled image counts each tile
        samples += sum(len(starts) for starts in batch["sample_starts"])
        answer_tokens += int(inputs["loss_mask"].sum())
        window_steps += 1
        if (step + 1) % tcfg["log_every"] == 0 or step + 1 == tcfg["steps"]:
            now = time.time()  # .item() below waits for the device, so the time is real
            elapsed = now - last_time
            record = {
                "step": step + 1,
                "loss": round(loss.item(), 5),
                "lr": lr,
                "grad_norm": round(float(grad_norm), 4),
                "tokens_per_s": round(tokens / elapsed, 1),
                "samples_per_s": round(samples / elapsed, 1),
                "images_per_s": round(images / elapsed, 1),
                "step_s": round(elapsed / window_steps, 4),
                "data_wait_s": round(data_wait / window_steps, 4),
                "answer_tokens": answer_tokens,
                "wall_s": round(now - start, 2),
            }
            if cuda:
                record["peak_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
            logger.log(record)
            print(
                f"step {record['step']:>5}  loss {record['loss']:.4f}  lr {lr:.2e}  "
                f"{record['tokens_per_s']:.0f} tok/s  {record['step_s']:.3f} s/step  "
                f"{record['wall_s']:.0f} s"
            )
            tokens, images, samples, window_steps, last_time = 0, 0, 0, 0, now
            data_wait = 0.0
        if tcfg.get("checkpoint_every") and (step + 1) % tcfg["checkpoint_every"] == 0:
            save_resume(run_dir, model, optimizer, step + 1)

    wall = time.time() - start
    save_checkpoint(run_dir, model, cfg, tokenizer, tcfg["steps"])
    (run_dir / RESUME_FILE).unlink(missing_ok=True)  # the final checkpoint replaces it
    if cuda:
        extra["peak_mem_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    write_meta(run_dir, cfg, dataset, model, device, dtype, train_seconds=round(wall, 1), **extra)
    logger.close()
    print(f"done in {wall / 60:.1f} min -> {run_dir}/checkpoint.pt")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Track A or Track B VLM.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, help="override train.steps (smoke runs)")
    parser.add_argument("--device", help="override train.device")
    parser.add_argument("--run-id", help="default: <run_name>-<time>-s<seed>")
    parser.add_argument("--init-from", help="stages 2-3: the previous stage's checkpoint.pt")
    parser.add_argument("--runs-root", help="override runs_root (Modal: a folder on the Volume)")
    parser.add_argument("--wandb", action="store_true", help="also log to Weights & Biases")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["config_file"] = args.config
    cfg.setdefault("run_name", Path(args.config).stem)
    if args.steps is not None:
        cfg["train"]["steps"] = args.steps
    if args.device is not None:
        cfg["train"]["device"] = args.device
    if args.init_from is not None:
        cfg["model"]["init_from"] = args.init_from
    if args.runs_root is not None:
        cfg["runs_root"] = args.runs_root
    train(cfg, args.run_id, args.wandb)


if __name__ == "__main__":
    main()

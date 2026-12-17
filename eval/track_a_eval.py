"""Track A eval: accuracy on held-out scenes by question type, and a grid of answers.

    uv run python -m eval.track_a_eval --run runs/<run_id>

1. Eval scenes are seeds EVAL_SEED_OFFSET .. EVAL_SEED_OFFSET + n - 1, the
   same seeds pipeline stage 4 removed from training (by sha256 and scene
   parameters). n comes from `decontaminate.track_a_eval_scenes`.
2. Each question is asked on its own, right after the image, in the packed
   format: [image x 64] Question: <q>\\nAnswer:
   Training shuffles the turns of a sample (pack.shuffle_turns), so every
   question type was seen in this first position.
3. Every Track A answer is one token (track_a/tokenizer.py), so the
   prediction is the argmax over the whole vocabulary at the last prompt
   position: greedy decoding of one token. A prediction like "circle" for a
   counting question counts as wrong.
4. Wrong answers get a failure type (over by 1, wrong color, missed the
   letter, ...). eval_grid.png shows right and wrong examples per group;
   Unit 7 uses it.
5. A greedy caption for the first `caption_scenes` scenes, scored by exact
   match, as a check that the model does more than single tokens. Decoding
   stops at the first "." (every caption ends with one), see generate_captions.

Writes runs/<run_id>/eval.json and runs/<run_id>/eval_grid.png.
"""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from pipeline.common import encode_png, git_commit
from pipeline.load import decode_resized
from track_a.scenes import COLORS, EVAL_SEED_OFFSET, LETTERS, SHAPES, make_scene
from track_a.tokenizer import SceneTokenizer
from train.train import build_model, git_dirty, pick_device

QUESTION_TYPES = ["counting", "color", "position", "shape", "glyph"]
CAPTION_PROMPT = "Describe the image."

# ---------------------------------------------------------------------------
# 1. Questions and failure types
# ---------------------------------------------------------------------------


def question_type(question: str) -> str:
    if question.startswith("How many"):
        return "counting"
    if question.startswith("What color"):
        return "color"
    if question.startswith("What shape"):
        return "shape"
    if "letter" in question:
        return "glyph"
    if " left of " in question or " above " in question:
        return "position"
    raise ValueError(f"unknown question {question!r}")


def template(question: str) -> str:
    """The question with its color, shape and letter words replaced by slots."""
    t = re.sub(rf"\b({'|'.join(SHAPES)})s?\b", "<shape>", question)
    return re.sub(rf"\b({'|'.join(COLORS)})\b", "<color>", t)


def yes_no_failure(pred: str, truth: str) -> str:
    if pred not in ("yes", "no"):
        return "not yes/no"
    return f"said {pred}, truth {truth}"


def failure_type(question: str, pred: str, truth: str) -> str:
    """'correct', or a short name for how the answer is wrong."""
    if pred == truth:
        return "correct"
    qtype = question_type(question)
    if qtype == "counting":
        if not pred.isdigit():
            return "not a number"
        off = int(pred) - int(truth)
        return {1: "over by 1", -1: "under by 1"}.get(off, "off by 2+")
    if qtype == "color":
        return "wrong color" if pred in COLORS else "not a color"
    if qtype == "shape":
        return "wrong shape" if pred in SHAPES else "not a shape"
    if qtype == "position":
        return yes_no_failure(pred, truth)
    if question == "Is there a letter in the image?":
        return {"no": "missed the letter", "yes": "saw a letter not there"}.get(pred, "not yes/no")
    return "wrong letter" if pred in LETTERS else "not a letter"


# ---------------------------------------------------------------------------
# 2. Model and inputs
# ---------------------------------------------------------------------------


def load_run(run_dir: Path, device: torch.device):
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    tokenizer = SceneTokenizer(ckpt["vocab"])
    model = build_model(cfg, tokenizer.vocab_size)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), tokenizer, cfg


def scene_pixels(scene, image_size: int) -> torch.Tensor:
    """The same bytes -> pixels path as training: PNG, then pipeline/load.py's decode."""
    pixels = decode_resized(encode_png(scene.image), image_size)
    return torch.from_numpy(pixels).permute(2, 0, 1).float() / 127.5 - 1.0


def prompt_ids(tokenizer, question: str, image_tokens: int, image_token_id: int) -> list[int]:
    # Same text as pipeline/pack.py:tokenize_sample.
    return [image_token_id] * image_tokens + tokenizer.encode(f"Question: {question}\nAnswer:")


def right_pad(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad at the end. The causal mask hides padding from every real token."""
    lengths = torch.tensor([len(s) for s in seqs])
    out = torch.full((len(seqs), int(lengths.max())), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s)
    return out, lengths


@torch.inference_mode()
def next_tokens(model, ids, lengths, images, device) -> torch.Tensor:
    logits, _ = model(ids.to(device), images.to(device), use_sdpa=True)
    last = logits[torch.arange(len(ids)), lengths.to(device) - 1]  # (B, vocab)
    return last.argmax(-1).cpu()


# ---------------------------------------------------------------------------
# 3. Question answering
# ---------------------------------------------------------------------------


def answer_questions(model, tokenizer, cfg, scenes, device, batch_size: int) -> list[dict]:
    pcfg, size = cfg["pack"], cfg["load"]["image_size"]
    items = [(s, q, a) for s in scenes for q, a in s.qa]
    pixels = {s.seed: scene_pixels(s, size) for s in scenes}
    results = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        seqs = [
            prompt_ids(tokenizer, q, pcfg["image_tokens"], pcfg["image_token_id"])
            for _, q, _ in batch
        ]
        ids, lengths = right_pad(seqs, tokenizer.pad_token_id)
        images = torch.stack([pixels[s.seed] for s, _, _ in batch])
        preds = next_tokens(model, ids, lengths, images, device)
        for (scene, q, a), p in zip(batch, preds.tolist(), strict=True):
            pred = tokenizer.decode([p]) or tokenizer.vocab[p]
            results.append(
                {
                    "seed": scene.seed,
                    "question": q,
                    "answer": a,
                    "pred": pred,
                    "type": question_type(q),
                    "template": template(q),
                    "failure": failure_type(q, pred, a),
                }
            )
    return results


def generate_captions(model, tokenizer, cfg, scenes, device, max_tokens: int = 80) -> list[str]:
    """Greedy decoding without a KV cache: one full forward per new token."""
    pcfg, size = cfg["pack"], cfg["load"]["image_size"]
    prompt = prompt_ids(tokenizer, CAPTION_PROMPT, pcfg["image_tokens"], pcfg["image_token_id"])
    seqs = [list(prompt) for _ in scenes]
    done = [False] * len(scenes)
    images = torch.stack([scene_pixels(s, size) for s in scenes])
    # Stop at the caption's final ".". The "\n" that ends a turn has loss mask 0
    # in pipeline/pack.py, so the model never learns to emit it.
    stop = {tokenizer.ids["."], tokenizer.ids["\n"], tokenizer.eos_token_id}
    for _ in range(max_tokens):
        ids, lengths = right_pad(seqs, tokenizer.pad_token_id)
        preds = next_tokens(model, ids, lengths, images, device).tolist()
        for i, p in enumerate(preds):
            if not done[i]:
                seqs[i].append(p)
                done[i] = p in stop
        if all(done):
            break
    return [tokenizer.decode(s[len(prompt) :]).strip() for s in seqs]


# ---------------------------------------------------------------------------
# 4. Summaries
# ---------------------------------------------------------------------------


def accuracy_by(results: list[dict], key: str) -> dict:
    groups = defaultdict(list)
    for r in results:
        groups[r[key]].append(r)
    out = {}
    for name, rs in sorted(groups.items()):
        correct = sum(r["failure"] == "correct" for r in rs)
        # Always answering the most common true answer of the group: a floor
        # that tells "learned something" apart from "learned the answer prior".
        majority = Counter(r["answer"] for r in rs).most_common(1)[0][1]
        out[name] = {
            "n": len(rs),
            "correct": correct,
            "accuracy": round(correct / len(rs), 4),
            "majority_baseline": round(majority / len(rs), 4),
        }
    return out


def failures_by_type(results: list[dict]) -> dict:
    out = {t: Counter() for t in QUESTION_TYPES}
    for r in results:
        if r["failure"] != "correct":
            out[r["type"]][r["failure"]] += 1
    return {t: dict(c.most_common()) for t, c in out.items()}


# ---------------------------------------------------------------------------
# 5. Grid: right and wrong answers grouped by failure type
# ---------------------------------------------------------------------------

TILE_IMAGE = 128  # 64 px scenes shown at 2x, nearest neighbour so pixels stay sharp
TILE_W, TILE_H = 176, 128 + 46
LABEL_W = 170
GREEN, RED = (30, 150, 60), (200, 40, 40)


def wrap(text: str, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line]


def draw_tile(scene, r: dict, font) -> Image.Image:
    tile = Image.new("RGB", (TILE_W, TILE_H), (255, 255, 255))
    draw = ImageDraw.Draw(tile)
    color = GREEN if r["failure"] == "correct" else RED
    image = scene.image.resize((TILE_IMAGE, TILE_IMAGE), Image.Resampling.NEAREST)
    x = (TILE_W - TILE_IMAGE) // 2
    tile.paste(image, (x, 2))
    draw.rectangle([x - 2, 0, x + TILE_IMAGE + 1, TILE_IMAGE + 3], outline=color, width=2)
    lines = wrap(r["question"], 30)[:2] + [f"pred {r['pred']}  true {r['answer']}"]
    for i, line in enumerate(lines):
        draw.text(
            (4, TILE_IMAGE + 6 + 13 * i), line, fill=color if i == 2 else (0, 0, 0), font=font
        )
    return tile


def grid_groups(results: list[dict], per_group: int) -> list[tuple[str, list[dict]]]:
    """Per question type: a row of correct answers, then one row per failure type."""
    groups = []
    for qtype in QUESTION_TYPES:
        rs = [r for r in results if r["type"] == qtype]
        by_failure = defaultdict(list)
        for r in rs:
            by_failure[r["failure"]].append(r)
        names = ["correct"] + sorted(
            (f for f in by_failure if f != "correct"), key=lambda f: -len(by_failure[f])
        )
        for name in names:
            if by_failure[name]:
                label = f"{qtype}\n{name}\n{len(by_failure[name])} of {len(rs)}"
                groups.append((label, by_failure[name][:per_group]))
    return groups


def save_grid(results: list[dict], scenes: dict, path: Path, per_group: int) -> None:
    font = ImageFont.load_default(size=11)
    label_font = ImageFont.load_default(size=14)
    groups = grid_groups(results, per_group)
    grid = Image.new("RGB", (LABEL_W + per_group * TILE_W, len(groups) * TILE_H), "white")
    draw = ImageDraw.Draw(grid)
    for row, (label, rs) in enumerate(groups):
        y = row * TILE_H
        draw.line([0, y, grid.width, y], fill=(200, 200, 200))
        for i, line in enumerate(label.split("\n")):
            draw.text((8, y + 40 + 20 * i), line, fill=(0, 0, 0), font=label_font)
        for col, r in enumerate(rs):
            grid.paste(draw_tile(scenes[r["seed"]], r, font), (LABEL_W + col * TILE_W, y))
    grid.save(path)


# ---------------------------------------------------------------------------
# 6. Entry point
# ---------------------------------------------------------------------------


def evaluate(run_dir: Path, n_scenes: int | None = None, device_name: str = "auto") -> dict:
    start = time.time()
    device = pick_device(device_name)
    model, tokenizer, cfg = load_run(run_dir, device)
    ecfg = cfg["eval"]
    n_scenes = n_scenes or ecfg["scenes"]
    assert n_scenes <= cfg["decontaminate"]["track_a_eval_scenes"], (
        "eval scenes past decontaminate.track_a_eval_scenes were not removed from training"
    )
    seeds = range(EVAL_SEED_OFFSET, EVAL_SEED_OFFSET + n_scenes)
    scenes = [make_scene(s) for s in seeds]

    results = answer_questions(model, tokenizer, cfg, scenes, device, ecfg["batch_size"])
    caption_scenes = scenes[: ecfg.get("caption_scenes", 100)]
    captions = generate_captions(model, tokenizer, cfg, caption_scenes, device)

    correct = sum(r["failure"] == "correct" for r in results)
    report = {
        "run_id": run_dir.name,
        "checkpoint": str(run_dir / "checkpoint.pt"),
        "eval_commit": git_commit(),
        "eval_git_dirty": git_dirty(),
        "device": str(device),
        "eval_seeds": [seeds.start, seeds.stop - 1],
        "scenes": n_scenes,
        "questions": len(results),
        "accuracy": round(correct / len(results), 4),
        "by_type": accuracy_by(results, "type"),
        "by_template": accuracy_by(results, "template"),
        "failures": failures_by_type(results),
        "caption_exact_match": round(
            float(np.mean([c == s.caption for c, s in zip(captions, caption_scenes)])), 4
        ),
        "caption_examples": [
            {"seed": s.seed, "true": s.caption, "pred": c}
            for s, c in zip(caption_scenes[:8], captions)
        ],
        "seconds": round(time.time() - start, 1),
    }
    (run_dir / "eval.json").write_text(json.dumps(report, indent=2) + "\n")
    with open(run_dir / "eval_answers.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in results)
    save_grid(
        results, {s.seed: s for s in scenes}, run_dir / "eval_grid.png", ecfg["grid_per_group"]
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Track A run on held-out scenes.")
    parser.add_argument("--run", required=True, help="runs/<run_id> with checkpoint.pt")
    parser.add_argument("--scenes", type=int, help="override eval.scenes")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    report = evaluate(Path(args.run), args.scenes, args.device)
    print(f"accuracy {report['accuracy']:.1%} on {report['questions']} questions")
    for qtype, r in report["by_type"].items():
        print(
            f"  {qtype:>9}: {r['accuracy']:.1%} (n={r['n']}, majority {r['majority_baseline']:.1%})"
        )
    print(f"  caption exact match: {report['caption_exact_match']:.1%}")
    print(f"-> {args.run}/eval.json, {args.run}/eval_grid.png")


if __name__ == "__main__":
    main()

"""Track B eval: every metric in RESULTS.md, one task at a time. Read top to bottom.

    uv run python -m eval.track_b_eval --run runs/train/<run_id> --task cv_bench
    uv run python -m eval.track_b_eval --run runs/train/<run_id> --task all
    uv run python -m eval.track_b_eval --run runs/train/<run_id> --task coco_captions --limit 100

On Modal: `modal run scripts/modal_train.py --eval-run <run_id> --task all`.
Paths are relative to the Volume root, where the eval data lives
(docs/eval_sets.md; manifests built by pipeline/evalsets.py).

Tasks (RESULTS.md pre-registration and "Changes from pre-registration"):
1. cv_bench (primary): all 2,638 questions. The prompt lists options as
   "(A) ...". The model's next-token distribution after "Answer: (" is
   compared across the option letters; the highest is the prediction. The
   closing ")" is the same for every option, so this equals scoring the full
   option string up to that last token. Mean of 2D and 3D accuracy.
2. coco_captions (secondary): the 1,000 val2017 images with the lowest image
   ids, greedy, at most 30 new tokens, one fixed prompt. CIDEr-D from
   pycocoevalcap with its PTB tokenizer (needs Java).
3. mmbench (reference): dev EN, 4,329 rows, CircularEval: a question with n
   options is asked n times with the options rotated; it counts only if every
   rotation is right. The answer is the option letter with the highest
   next-token logit after "Answer:".
4. vqav2 (exploratory): the 26,333 questions on COCO val2017 images. Greedy,
   at most 10 tokens. VQA accuracy min(1, matches / 3) over the 10 human
   answers, after a simplified version of the official answer normalization
   (lowercase, punctuation, articles, number words).
5. textvqa (exploratory): val, 5,000 questions; same decoding and metric.
6. chartqa (exploratory): test, 2,500 rows; relaxed accuracy (numbers within
   5%, otherwise exact match after lowercasing), human and augmented reported
   separately and averaged.
7. synth_pages (exploratory, stage 3b): 300 held-out synthetic scanned pages,
   ~3 field questions each (amounts, dates, times, IDs, names; built by
   pipeline/synth_pages.py:build_heldout from seeds never trained on, half of
   them from two families never trained on). Greedy, at most 32 tokens.
   Exact match after `normalize_exact` (case, whitespace, trailing
   punctuation, currency symbols and codes, thousands separators). Reported
   overall, for seen and unseen families, and by answer kind.
8. synth_pages_hires (exploratory, v0.3): the same held-out seeds drawn at a
   1536 px long side with ordinary print sizes (configs/pipeline_v03_synth.yaml),
   scored like synth_pages. Each model reads them with its own tiling, so a
   v0.2 run sees them shrunk to its 672 px grid.
9. synth_charts (exploratory, v0.3): 300 held-out synthetic charts and tables
   (pipeline/synth_charts.py:build_heldout), half from two chart families
   never trained on, ~5 questions each: printed values, values read from a
   gridded axis, max / min, differences, sums, counts. Greedy, at most 16
   tokens. Two scores over every question: exact match (`normalize_exact`)
   and relaxed match (numbers within 5%, as ChartQA). Reported overall, for
   seen and unseen families, and by question kind.

Decoding has no KV cache: one full forward per new token, in batches.

Tiling (stage 3). When the run's config has `pack.tiling`, textvqa, chartqa
and synth_pages items are tiled the way pipeline/pack.py tiles document rows: the grid
comes from the image size (model/tiling.py:grid_for: the run's own grid rule,
v0.2 per-side caps with the training store's `max_side` or the v0.3 tile
budget), the prompt gets the tile markers, and every view goes through the
encoder. Other tasks are photos and keep a single view (224 or 512, the run's
`load.image_size`), as photo rows do in training. Scoring does not change.

Known gap: training images went through the pipeline's 512 px JPEG
normalization before the 224 px resize; eval images here are resized from the
original bytes. The difference is one JPEG re-encode.

Each task writes into the run directory: eval_<task>.json (metrics, counts,
commit, checkpoint step), eval_<task>_predictions.jsonl (every item) and
eval_<task>_samples.json (the first 20: image id, question, prediction,
reference). Eval images are never written out.
"""

import argparse
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from model import tiling
from pipeline import evalsets, pack
from pipeline.common import git_commit, load_config
from pipeline.load import decode_resized, decode_views
from pipeline.synth_values import normalize_exact
from train.train import build_model, git_dirty, pick_device

# The eval data locations come from the pipeline config that built them.
# On Modal the configs live at /root/configs (--pipeline-config).
PIPELINE_CONFIG = "configs/pipeline_full.yaml"
COCO_PROMPT = "Describe the image."  # = pack.caption_prompt in configs/pipeline_full.yaml
COCO_IMAGES = 1000
CAPTION_TOKENS = 30
SHORT_ANSWER_TOKENS = 10
CHART_ANSWER_TOKENS = 16
FIELD_ANSWER_TOKENS = 32  # the longest held-out answers are tracking numbers (~20 tokens)
# Relative to the Volume root, like the other eval data. Built by
# `modal run scripts/modal_pipeline.py --step heldout3b` (configs/pipeline_stage3b_synth.yaml).
SYNTH_PAGES = "data/eval/synth_pages/heldout.parquet"
# v0.3 held-out sets: `heldout_v03_3b` and `heldout_v03_charts` steps of scripts/modal_pipeline.py.
SYNTH_PAGES_HIRES = "data/eval/synth_pages/heldout_v03.parquet"
SYNTH_CHARTS = "data/eval/synth_charts/heldout.parquet"
BATCH_SIZE = 64
SAMPLES = 20
MMBENCH_SUFFIX = "Answer with the option's letter from the given choices directly."

# ---------------------------------------------------------------------------
# 1. Model and inputs
# ---------------------------------------------------------------------------


def load_run(run_dir: Path, device: torch.device):
    """The trained VLM from runs/<run_id>/checkpoint.pt, its config and tokenizer."""
    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    cfg = state["config"]
    tokenizer = pack.load_tokenizer(cfg["pack"].get("tokenizer", "smollm2"))
    # Random init, then every weight is overwritten by the checkpoint, so the
    # HF cache and the stage-1 checkpoint are not needed here.
    cfg["model"] = cfg["model"] | {"init": "scratch"}
    model = build_model(cfg, len(tokenizer))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), cfg, tokenizer, state["step"]


def prompt_ids(tokenizer, question: str, cfg: dict) -> list[int]:
    # Same text as pipeline/pack.py:tokenize_sample.
    pcfg = cfg["pack"]
    image = [pcfg.get("image_token_id", -200)] * pcfg["image_tokens"]
    return image + pack.encode(tokenizer, f"Question: {question}\nAnswer:")


def pixels(data: bytes, cfg: dict) -> torch.Tensor:
    """(3, H, W) in [-1, 1], the scaling train.to_model_inputs uses."""
    array = decode_resized(data, cfg["load"]["image_size"])
    # torch.tensor copies; decode_resized returns a read-only array.
    return torch.tensor(array).permute(2, 0, 1).float() / 127.5 - 1.0


def uses_tiling(cfg: dict) -> bool:
    return bool(cfg["pack"].get("tiling"))


def tiled_inputs(tokenizer, question: str, data: bytes, cfg: dict):
    """(prompt ids, views (V, 3, H, W)) for a tiled image: the grid, markers and
    views pipeline/pack.py and pipeline/load.py make for a training row."""
    pcfg, tcfg = cfg["pack"], cfg["pack"]["tiling"]
    width, height = Image.open(io.BytesIO(data)).size  # reads the header only
    grid = tiling.grid_for(width, height, tcfg)
    image, _ = tiling.image_token_ids(
        grid, lambda t: pack.encode(tokenizer, t), pcfg["image_tokens"], pcfg["image_token_id"]
    )
    ids = image + pack.encode(tokenizer, f"Question: {question}\nAnswer:")
    views = decode_views(data, grid, cfg["load"]["image_size"])
    return ids, torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2).float() / 127.5 - 1.0


def item_inputs(item: dict, tokenizer, cfg: dict):
    """(prompt ids, views (V, 3, H, W)) for an eval item; V is 1 unless it is tiled."""
    if item.get("tiled"):
        return tiled_inputs(tokenizer, item["question"], item["image"], cfg)
    return prompt_ids(tokenizer, item["question"], cfg), pixels(item["image"], cfg)[None]


@torch.inference_mode()
def last_logits(model, seqs: list[list[int]], images: torch.Tensor, pad_id: int, device):
    """(B, vocab) logits at the last real position of each sequence.

    Right padding: the causal mask hides the padding from every real token,
    so each row's last real position sees only its own prompt.
    """
    lengths = torch.tensor([len(s) for s in seqs])
    ids = torch.full((len(seqs), int(lengths.max())), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    with autocast:
        logits, _ = model(ids.to(device), images.to(device), use_sdpa=True)
    return logits[torch.arange(len(seqs)), lengths.to(device) - 1].float()


def batched(items: list, size: int = BATCH_SIZE):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def generate(model, tokenizer, cfg, device, items: list[dict], max_new: int) -> list[str]:
    """Greedy answers for items with `question` and `image` (bytes).

    Stops a row at the newline that ends an answer (pack scores it) or <eos>.
    """
    stop = {tokenizer.eos_token_id, *pack.encode(tokenizer, "\n")}
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out = []
    for chunk in batched(items):
        inputs = [item_inputs(it, tokenizer, cfg) for it in chunk]
        seqs = [ids for ids, _ in inputs]
        images = torch.cat([views for _, views in inputs])  # in row order, as splice expects
        starts = [len(s) for s in seqs]
        done = [False] * len(chunk)
        for _ in range(max_new):
            next_ids = last_logits(model, seqs, images, pad, device).argmax(-1).tolist()
            for i, t in enumerate(next_ids):
                if not done[i]:
                    done[i] = t in stop
                    if not done[i]:
                        seqs[i].append(t)
            if all(done):
                break
        out += [tokenizer.decode(s[st:]).strip() for s, st in zip(seqs, starts, strict=True)]
    return out


def pick_letters(model, tokenizer, cfg, device, items: list[dict], prefix: str) -> list[str]:
    """For items with `question`, `image` and `letters`: the letter whose token
    the model ranks highest right after `prefix` (" (" for CV-Bench, "" for MMBench)."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    prefix_ids = pack.encode(tokenizer, prefix) if prefix else []
    out = []
    for chunk in batched(items):
        inputs = [item_inputs(it, tokenizer, cfg) for it in chunk]
        seqs = [ids + prefix_ids for ids, _ in inputs]
        images = torch.cat([views for _, views in inputs])
        logits = last_logits(model, seqs, images, pad, device)
        for row, it in zip(logits, chunk, strict=True):
            ids = [letter_token(tokenizer, x, prefix) for x in it["letters"]]
            out.append(it["letters"][int(row[ids].argmax())])
    return out


def letter_token(tokenizer, letter: str, prefix: str) -> int:
    """The token id of `letter` as it appears right after `prefix`."""
    if prefix:  # " (A)" -> [" (", "A", ")"]: the letter is the second token
        ids = pack.encode(tokenizer, f"{prefix}{letter})")
        assert ids[: len(pack.encode(tokenizer, prefix))] == pack.encode(tokenizer, prefix)
        return ids[len(pack.encode(tokenizer, prefix))]
    ids = pack.encode(tokenizer, f" {letter}")  # after "Answer:" the letter carries a space
    assert len(ids) == 1, (letter, ids)
    return ids[0]


# ---------------------------------------------------------------------------
# 2. Eval data: images and questions per set
# ---------------------------------------------------------------------------


def parquet_rows(paths: list[str], columns: list[str]):
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            yield from batch.to_pylist()


def catalog_images(catalog_path: str, keep=None) -> dict[str, dict]:
    """Catalog rows (with image bytes from the fetch shards), keyed by image_key."""
    from pipeline import catalog
    from pipeline.fetch import read_shard

    rows = [r for r in catalog.read_catalogs([catalog_path]) if keep is None or keep(r)]
    wanted = {r["image_key"]: r for r in rows}
    out = {}
    for shard in sorted({r["image_shard"] for r in rows}):
        for rec in read_shard(shard, keys=set(wanted)):
            out[rec["key"]] = wanted[rec["key"]] | {"bytes": rec["image"]}
    return out


def coco_val_images(pipeline_cfg: dict, image_ids: set[int] | None = None) -> dict[int, dict]:
    """COCO val2017 images by image id (the catalog the eval manifests were built from)."""
    path = f"{pipeline_cfg['catalog']['dir']}/coco_val2017.parquet"
    keep = None if image_ids is None else (lambda r: r["source_id"] in image_ids)
    return {r["source_id"]: r for r in catalog_images(path, keep).values()}


def read_manifest(pipeline_cfg: dict, name: str) -> list[dict]:
    path = Path(pipeline_cfg["eval_sets"]["dir"]) / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---------------------------------------------------------------------------
# 3. Answer scoring
# ---------------------------------------------------------------------------

NUMBER_WORDS = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}  # fmt: skip


def normalize_answer(text: str) -> str:
    """A simplified VQA answer normalization: lowercase, drop punctuation except
    in numbers, drop articles, number words to digits."""
    text = text.lower().replace("\n", " ").strip()
    text = re.sub(r"(?<!\d)[.,](?!\d)|[;:!?'\"()\[\]/\\-]", " ", text)
    words = [NUMBER_WORDS.get(w, w) for w in text.split() if w not in {"a", "an", "the"}]
    return " ".join(words)


def vqa_accuracy(prediction: str, answers: list[str]) -> float:
    """min(1, number of humans who gave this answer / 3)."""
    pred = normalize_answer(prediction)
    return min(1.0, sum(normalize_answer(a) == pred for a in answers) / 3)


def relaxed_match(prediction: str, label: str) -> bool:
    """ChartQA relaxed accuracy: numbers within 5% of the label, else exact match."""
    pred, gold = prediction.strip().rstrip(".%").lower(), label.strip().rstrip(".%").lower()
    try:
        p, g = float(pred.replace(",", "")), float(gold.replace(",", ""))
    except ValueError:
        return pred == gold
    return p == g if g == 0 else abs(p - g) / abs(g) <= 0.05


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def exact_match(prediction: str, reference: str) -> bool:
    """synth_pages: the same printed value, up to `normalize_exact`."""
    return normalize_exact(prediction) == normalize_exact(reference)


# ---------------------------------------------------------------------------
# 4. Tasks. Each returns (metrics, predictions); predictions carry the
#    sample fields: image_id, question, prediction, reference.
# ---------------------------------------------------------------------------


def cv_bench(model, cfg, tokenizer, device, limit, pipeline_cfg):
    cols = ["idx", "type", "task", "image", "prompt", "answer"]
    rows = list(parquet_rows(pipeline_cfg["eval_sets"]["cv_bench_parquet"], cols))[:limit]
    items = [
        {"question": r["prompt"], "image": evalsets.image_bytes(r["image"]),
         "letters": re.findall(r"\(([A-F])\)", r["prompt"])}
        for r in rows
    ]  # fmt: skip
    letters = pick_letters(model, tokenizer, cfg, device, items, prefix=" (")
    predictions = [
        {"image_id": f"cv_bench/{r['type']}/{r['idx']}", "type": r["type"], "task": r["task"],
         "question": r["prompt"], "prediction": f"({x})", "reference": r["answer"],
         "correct": f"({x})" == r["answer"]}
        for r, x in zip(rows, letters, strict=True)
    ]  # fmt: skip
    by_type = {t: mean([p["correct"] for p in predictions if p["type"] == t]) for t in ("2D", "3D")}
    present = [v for v in by_type.values() if v is not None]
    return {
        "cv_bench_accuracy": mean(present),
        "accuracy_2d": by_type["2D"],
        "accuracy_3d": by_type["3D"],
        "questions": len(predictions),
    }, predictions


def cider(predictions: list[dict]) -> float:
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    tok = PTBTokenizer()
    refs = tok.tokenize(
        {p["image_id"]: [{"caption": c} for c in p["references"]] for p in predictions}
    )
    hyps = tok.tokenize({p["image_id"]: [{"caption": p["prediction"]}] for p in predictions})
    score, _ = Cider().compute_score(refs, hyps)
    return float(score)


def coco_captions(model, cfg, tokenizer, device, limit, pipeline_cfg):
    images = coco_val_images(pipeline_cfg)
    rows = [images[i] for i in sorted(images)][: limit or COCO_IMAGES]
    items = [{"question": COCO_PROMPT, "image": r["bytes"]} for r in rows]
    captions = generate(model, tokenizer, cfg, device, items, CAPTION_TOKENS)
    predictions = [
        {"image_id": r["source_id"], "question": COCO_PROMPT, "prediction": c,
         "reference": r["captions"][0], "references": r["captions"]}
        for r, c in zip(rows, captions, strict=True)
    ]  # fmt: skip
    return {"cider": cider(predictions), "images": len(predictions)}, predictions


def mmbench_prompt(row: dict, options: list[str]) -> str:
    hint = row["hint"] if row["hint"] not in (None, "nan") else ""
    lines = [hint, row["question"]] if hint else [row["question"]]
    lines += [f"{'ABCD'[i]}. {opt}" for i, opt in enumerate(options)]
    return "\n".join([*lines, MMBENCH_SUFFIX])


def mmbench(model, cfg, tokenizer, device, limit, pipeline_cfg):
    cols = ["index", "question", "hint", "A", "B", "C", "D", "answer", "category", "image"]
    rows = list(parquet_rows(pipeline_cfg["eval_sets"]["mmbench_parquet"], cols))[:limit]
    items, keys, first = [], [], {}
    for r in rows:
        first[r["index"]] = len(items)  # rotation 0 of this question
        options = [r[k] for k in "ABCD" if r[k] not in (None, "nan")]
        answer = "ABCD".index(r["answer"])
        image = evalsets.image_bytes(r["image"])
        for shift in range(len(options)):  # CircularEval: every rotation of the options
            rotated = options[shift:] + options[:shift]
            items.append({"question": mmbench_prompt(r, rotated), "image": image,
                          "letters": list("ABCD"[: len(options)])})  # fmt: skip
            keys.append((r["index"], "ABCD"[(answer - shift) % len(options)]))
    letters = pick_letters(model, tokenizer, cfg, device, items, prefix="")
    by_question: dict = {}
    for (index, gold), pred in zip(keys, letters, strict=True):
        by_question.setdefault(index, []).append(pred == gold)
    predictions = []
    for r in rows:
        i = first[r["index"]]
        predictions.append(
            {"image_id": f"mmbench_dev/{r['index']}", "category": r["category"],
             "question": items[i]["question"], "prediction": letters[i],
             "reference": r["answer"], "circular_correct": all(by_question[r["index"]]),
             "rotations": len(by_question[r["index"]])}
        )  # fmt: skip
    return {
        "mmbench_circular_accuracy": mean([p["circular_correct"] for p in predictions]),
        "mmbench_vanilla_accuracy": mean([p["prediction"] == p["reference"] for p in predictions]),
        "questions": len(predictions),
        "forwards": len(items),
    }, predictions


def short_answers(model, cfg, tokenizer, device, rows, images, max_new, tiled=False):
    items = [
        {"question": r["question"], "image": images[r["image_id"]]["bytes"], "tiled": tiled}
        for r in rows
    ]
    return generate(model, tokenizer, cfg, device, items, max_new)


def vqav2(model, cfg, tokenizer, device, limit, pipeline_cfg):
    rows = read_manifest(pipeline_cfg, "vqav2")[:limit]
    images = coco_val_images(pipeline_cfg, {r["image_id"] for r in rows})
    rows = [r for r in rows if r["image_id"] in images]
    answers = short_answers(model, cfg, tokenizer, device, rows, images, SHORT_ANSWER_TOKENS)
    predictions = [
        {"image_id": r["image_id"], "question_id": r["question_id"], "question": r["question"],
         "prediction": a, "reference": r["multiple_choice_answer"],
         "answer_type": r["answer_type"], "accuracy": vqa_accuracy(a, r["answers"])}
        for r, a in zip(rows, answers, strict=True)
    ]  # fmt: skip
    by_type = {
        t: mean([p["accuracy"] for p in predictions if p["answer_type"] == t])
        for t in sorted({p["answer_type"] for p in predictions})
    }
    return {
        "vqav2_accuracy": mean([p["accuracy"] for p in predictions]),
        "by_answer_type": by_type,
        "questions": len(predictions),
    }, predictions


def textvqa(model, cfg, tokenizer, device, limit, pipeline_cfg):
    rows = read_manifest(pipeline_cfg, "textvqa_val")[:limit]
    path = f"{pipeline_cfg['catalog']['dir']}/textvqa_val.parquet"
    # Catalog image keys are open_images/<TextVQA image_id>.
    images = {k.split("/")[-1]: v for k, v in catalog_images(path).items()}
    missing = sum(r["image_id"] not in images for r in rows)
    rows = [r for r in rows if r["image_id"] in images]
    answers = short_answers(
        model, cfg, tokenizer, device, rows, images, SHORT_ANSWER_TOKENS, uses_tiling(cfg)
    )
    predictions = [
        {"image_id": r["image_id"], "question_id": r["question_id"], "question": r["question"],
         "prediction": a, "reference": r["answers"][0], "accuracy": vqa_accuracy(a, r["answers"])}
        for r, a in zip(rows, answers, strict=True)
    ]  # fmt: skip
    return {
        "textvqa_accuracy": mean([p["accuracy"] for p in predictions]),
        "tiled": uses_tiling(cfg),
        "questions": len(predictions),
        "questions_without_image": missing,
    }, predictions


def chartqa(model, cfg, tokenizer, device, limit, pipeline_cfg):
    cols = ["image", "query", "label", "human_or_machine"]
    rows = list(parquet_rows(pipeline_cfg["eval_sets"]["chartqa_parquet"], cols))[:limit]
    items = [
        {
            "question": r["query"],
            "image": evalsets.image_bytes(r["image"]),
            "tiled": uses_tiling(cfg),
        }
        for r in rows
    ]
    answers = generate(model, tokenizer, cfg, device, items, CHART_ANSWER_TOKENS)
    predictions = []
    for i, (r, a) in enumerate(zip(rows, answers, strict=True)):
        label = r["label"][0] if isinstance(r["label"], list) else r["label"]
        predictions.append(
            {"image_id": f"chartqa_test/{i}", "question": r["query"], "prediction": a,
             "reference": label, "split": "human" if r["human_or_machine"] == 0 else "augmented",
             "correct": relaxed_match(a, label)}
        )  # fmt: skip
    by_split = {
        s: mean([p["correct"] for p in predictions if p["split"] == s])
        for s in ("human", "augmented")
    }
    present = [v for v in by_split.values() if v is not None]
    return {
        "chartqa_relaxed_accuracy": mean(present),
        "accuracy_human": by_split["human"],
        "accuracy_augmented": by_split["augmented"],
        "tiled": uses_tiling(cfg),
        "questions": len(predictions),
    }, predictions


def synth_pages_path(pipeline_cfg: dict) -> str:
    return pipeline_cfg.get("eval_sets", {}).get("synth_pages_parquet", SYNTH_PAGES)


def synth_pages(model, cfg, tokenizer, device, limit, pipeline_cfg, path=None):
    pages = pq.read_table(path or synth_pages_path(pipeline_cfg)).to_pylist()
    questions = [(page, q, a, kind) for page in pages for q, a, kind in json.loads(page["qa"])]
    questions = questions[:limit]
    items = [{"question": q, "image": page["image"], "tiled": uses_tiling(cfg)}
             for page, q, _, _ in questions]  # fmt: skip
    answers = generate(model, tokenizer, cfg, device, items, FIELD_ANSWER_TOKENS)
    predictions = [
        {"image_id": page["id"], "family": page["family"], "unseen_family": page["unseen_family"],
         "kind": kind, "question": q, "prediction": p, "reference": a,
         "correct": exact_match(p, a)}
        for (page, q, a, kind), p in zip(questions, answers, strict=True)
    ]  # fmt: skip

    def accuracy_by(key) -> dict:
        groups = sorted({key(p) for p in predictions})
        return {g: mean([p["correct"] for p in predictions if key(p) == g]) for g in groups}

    by_split = accuracy_by(lambda p: "unseen" if p["unseen_family"] else "seen")
    return {
        "synth_pages_exact_match": mean([p["correct"] for p in predictions]),
        "accuracy_seen_families": by_split.get("seen"),
        "accuracy_unseen_families": by_split.get("unseen"),
        "by_kind": accuracy_by(lambda p: p["kind"]),
        "by_family": accuracy_by(lambda p: p["family"]),
        "tiled": uses_tiling(cfg),
        "pages": len({p["image_id"] for p in predictions}),
        "questions": len(predictions),
    }, predictions


def synth_pages_hires(model, cfg, tokenizer, device, limit, pipeline_cfg):
    """synth_pages on the 1536 px copies of the held-out pages; metric names
    keep the synth_pages_ prefix so one reader handles both files."""
    path = pipeline_cfg.get("eval_sets", {}).get("synth_pages_hires_parquet", SYNTH_PAGES_HIRES)
    return synth_pages(model, cfg, tokenizer, device, limit, pipeline_cfg, path)


def synth_charts_path(pipeline_cfg: dict) -> str:
    return pipeline_cfg.get("eval_sets", {}).get("synth_charts_parquet", SYNTH_CHARTS)


def synth_charts(model, cfg, tokenizer, device, limit, pipeline_cfg):
    charts = pq.read_table(synth_charts_path(pipeline_cfg)).to_pylist()
    questions = [(c, q, a, kind) for c in charts for q, a, kind in json.loads(c["qa"])][:limit]
    items = [{"question": q, "image": c["image"], "tiled": uses_tiling(cfg)}
             for c, q, _, _ in questions]  # fmt: skip
    answers = generate(model, tokenizer, cfg, device, items, CHART_ANSWER_TOKENS)
    predictions = [
        {"image_id": c["id"], "family": c["family"], "unseen_family": c["unseen_family"],
         "labeled": c["labeled"], "kind": kind, "question": q, "prediction": p, "reference": a,
         "correct": exact_match(p, a), "relaxed_correct": relaxed_match(p, a)}
        for (c, q, a, kind), p in zip(questions, answers, strict=True)
    ]  # fmt: skip

    def by(key, field="correct") -> dict:
        groups = sorted({key(p) for p in predictions})
        return {g: mean([p[field] for p in predictions if key(p) == g]) for g in groups}

    def split(p: dict) -> str:
        return "unseen" if p["unseen_family"] else "seen"

    return {
        "synth_charts_exact_match": mean([p["correct"] for p in predictions]),
        "synth_charts_relaxed_accuracy": mean([p["relaxed_correct"] for p in predictions]),
        "exact_by_split": by(split),
        "relaxed_by_split": by(split, "relaxed_correct"),
        "exact_by_kind": by(lambda p: p["kind"]),
        "relaxed_by_kind": by(lambda p: p["kind"], "relaxed_correct"),
        "exact_by_family": by(lambda p: p["family"]),
        "tiled": uses_tiling(cfg),
        "charts": len({p["image_id"] for p in predictions}),
        "questions": len(predictions),
    }, predictions


# ---------------------------------------------------------------------------
# 5. Run tasks and log them into the run directory
# ---------------------------------------------------------------------------

TASKS = {
    "cv_bench": cv_bench,
    "coco_captions": coco_captions,
    "mmbench": mmbench,
    "vqav2": vqav2,
    "textvqa": textvqa,
    "chartqa": chartqa,
    "synth_pages": synth_pages,
    "synth_pages_hires": synth_pages_hires,
    "synth_charts": synth_charts,
}

# Held-out sets built by a pipeline step, not downloaded: (path, step that builds it).
BUILT_SETS = {
    "synth_pages": (synth_pages_path, "heldout3b"),
    "synth_pages_hires": (
        lambda c: c.get("eval_sets", {}).get("synth_pages_hires_parquet", SYNTH_PAGES_HIRES),
        "heldout_v03_3b",
    ),
    "synth_charts": (synth_charts_path, "heldout_v03_charts"),
}


def write_task(run_dir: Path, task: str, result: dict, predictions: list[dict]) -> None:
    (run_dir / f"eval_{task}.json").write_text(json.dumps(result, indent=2) + "\n")
    with open(run_dir / f"eval_{task}_predictions.jsonl", "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in predictions)
    keep = ("image_id", "question", "prediction", "reference")
    samples = [{k: p.get(k) for k in keep} for p in predictions[:SAMPLES]]
    (run_dir / f"eval_{task}_samples.json").write_text(json.dumps(samples, indent=2) + "\n")


def evaluate(
    run_dir: Path,
    task: str,
    limit: int | None = None,
    device_name: str = "auto",
    pipeline_config: str = PIPELINE_CONFIG,
) -> list[dict]:
    pipeline_cfg = load_config(pipeline_config)
    for name, (path_of, step) in BUILT_SETS.items():
        # Checked before the model loads, so `--task all` does not fail at its last task.
        if task in (name, "all") and not Path(path_of(pipeline_cfg)).exists():
            raise SystemExit(f"{path_of(pipeline_cfg)} is missing; build it with "
                             f"`uv run modal run scripts/modal_pipeline.py --step {step}`")  # fmt: skip
    device = pick_device(device_name)
    model, cfg, tokenizer, step = load_run(run_dir, device)
    results = []
    for name in TASKS if task == "all" else [task]:
        start = time.time()
        metric, predictions = TASKS[name](model, cfg, tokenizer, device, limit, pipeline_cfg)
        result = {
            "task": name,
            "run_id": run_dir.name,
            "checkpoint_step": step,
            "limit": limit,  # not null means a partial eval: never a reported number
            "commit": git_commit(),
            "git_dirty": git_dirty(),
            "device": str(device),
            "seconds": round(time.time() - start, 1),
            **metric,
        }
        write_task(run_dir, name, result, predictions)
        print(json.dumps(result), flush=True)
        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Track B run.")
    parser.add_argument("--run", required=True, help="the run directory with checkpoint.pt")
    parser.add_argument("--task", choices=[*sorted(TASKS), "all"], required=True)
    parser.add_argument("--limit", type=int, help="first N items only (smoke checks)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pipeline-config", default=PIPELINE_CONFIG)
    args = parser.parse_args()
    evaluate(Path(args.run), args.task, args.limit, args.device, args.pipeline_config)


if __name__ == "__main__":
    main()

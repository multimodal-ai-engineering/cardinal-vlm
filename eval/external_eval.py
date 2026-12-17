"""External baselines (SmolVLM) through our eval harness. Read top to bottom.

    # setup, the only network use: pinned weights into the HF cache (or a folder)
    uv run python -m eval.external_eval --fetch smolvlm-256m
    uv run python -m eval.external_eval --fetch smolvlm-256m --local-dir <scratch folder>

    # eval, offline: one task or all eight
    uv run python -m eval.external_eval --model smolvlm-256m --task all
    uv run python -m eval.external_eval --model smolvlm-256m --task cv_bench --limit 50

On Modal: `modal run scripts/modal_train.py --eval-external smolvlm-256m --task all`.

Why. A number for Cardinal means little alone. This file puts other small
VLMs through the same eval sets, the same item order, the same scoring
functions and the same output files as eval/track_b_eval.py (TASKS 1-9) and
eval/text_only_eval.py (ARC), so the rows in runs/track_b_evals.jsonl compare
like for like. Data loading and scoring are imported from those two files;
only the model calls are new. The task functions below mirror
track_b_eval.py section 4 line for line: a change there must be copied here.

Models (Hub revisions are commit hashes, checked on the Hub API 2026-12-03;
license apache-2.0 on both model cards; LICENSES.md lists them as EVAL-ONLY):
- smolvlm-256m: HuggingFaceTB/SmolVLM-256M-Instruct (SigLIP base/16 at 512 px,
  93M, + SmolLM2-135M-Instruct).
- smolvlm-500m: HuggingFaceTB/SmolVLM-500M-Instruct (same encoder +
  SmolLM2-360M-Instruct).
Both load as Idefics3ForConditionalGeneration with Idefics3Processor in
transformers 5.24.1 (AutoModelForImageTextToText, AutoProcessor; read from
the installed source, models/idefics3/, on 2026-12-03).

What stays the same as ours
- Eval items, their order, --limit semantics, and every scorer:
  normalize_answer/vqa_accuracy, relaxed_match, exact_match (normalize_exact),
  CIDEr-D, CircularEval, ARC acc/acc_norm.
- Greedy decoding, the same max new tokens per task (10 short answers,
  16 ChartQA, 30 captions, 32 synth_pages), the same stop rule: an answer
  ends at the "\\n" token or at the end-of-turn token (<end_of_utterance> here,
  <eos> for ours). The text is stripped as ours is.
- Multiple choice reads the next-token logits over the same letter tokens
  after the same text: "A".."F" right after "Answer: (" for CV-Bench,
  " A".." D" right after "Answer:" for MMBench (track_b_eval.letter_token;
  SmolVLM's tokenizer is SmolLM2's, so the ids are the same).
- ARC: the same plain context "Question: {q}\\nAnswer:" and continuation
  " {option}", tokenized separately, no special tokens, scored by
  text_only_eval.score_questions on the VLM's language model (no image).
- bf16 on CUDA (SmolVLM's own dtype; ours runs under bf16 autocast), fp32 elsewhere.

Where the prompt necessarily differs, and why
1. Chat template. SmolVLM is an instruct model trained on its chat format:
   "<|im_start|>User:<image>{text}<end_of_utterance>\\nAssistant:". Ours was
   trained on "[image] Question: {text}\\nAnswer:". Each model gets its own
   format; the answer cue is "Assistant:" in place of "Answer:".
2. Image tokens and resolution. Each model uses its own image processor.
   SmolVLM's default resizes the longest edge to 2048 px, cuts 512 px crops
   (up to 4 x 4) plus a global 512 view, 64 tokens each: a 640 x 480 photo
   becomes 13 views, 832 image tokens. Ours uses one 224 view for photos and
   up to 3 x 3 tiles of 224 + a global view for documents (textvqa, chartqa,
   synth_pages). SmolVLM sees far more pixels per image; that is its
   default and part of what is compared.
3. Answer-length instruction (prompt style "instruct", the default). Our
   model was trained on short answers after "Answer:", so the format alone
   asks for a short answer. An instruct model given only the question
   answers in a full sentence ("The total is 10.34."), which exact match and
   VQA accuracy score as wrong. So we add the standard short-answer
   instruction used for these benchmarks in lmms-eval:
     vqav2, textvqa, chartqa, synth_pages: "{question}\\nAnswer the question
       using a single word or phrase."
     coco_captions: "Provide a one-sentence caption for the provided image."
       in place of our "Describe the image."
   CV-Bench and MMBench text is unchanged (the MMBench prompt already ends
   with "Answer with the option's letter from the given choices directly.").
   `--plain-prompts` drops these instructions and sends our exact question
   text; it logs under a separate run id (`ext_<model>-plain`) so the effect
   of the instruction can be read off directly.
4. Multiple-choice cue. The letter is read after "Assistant: Answer:" (MMBench)
   or "Assistant: Answer: (" (CV-Bench). " Answer:" is added after the chat
   template's "Assistant:" because SmolVLM, asked these questions freely,
   replies "Answer: B": read straight after "Assistant:", the letter logits
   sit where the model expects the word "Answer" and disagree with its own
   generated choice (checked on drawn test images, 2026-12-03). With the
   cue, the text before the letter matches ours. On that check the read-out
   agreed with the generated letter 4/4 for MMBench and 3/4 for CV-Bench:
   SmolVLM writes "Answer: D", without the parenthesis CV-Bench options use.
   So cv_bench also logs `cv_bench_accuracy_letter_only`, the letter read
   after "Answer:" with no "(" (MMBench style). The headline
   `cv_bench_accuracy` keeps the same option string as ours.
5. ARC uses the plain context, not the chat template, for both models: the
   lm-evaluation-harness default, and what we score our base model with.

Output, as eval/track_b_eval.py writes it, into runs/<run_id>/ (run id
`ext_<model>` or `ext_<model>-plain`): eval_<task>.json, _predictions.jsonl
and _samples.json per task, plus meta.json (model, revision, prompt style).
`checkpoint_step` is null; `model_revision` names the weights instead.
"""

import argparse
import io
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image

from eval import text_only_eval
from eval import track_b_eval as ev
from pipeline import evalsets
from pipeline.common import git_commit, load_config
from train.train import git_dirty, pick_device

EXTERNAL = {
    "smolvlm-256m": {
        "repo_id": "HuggingFaceTB/SmolVLM-256M-Instruct",
        "revision": "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
        "license": "apache-2.0",
        "language_model": "SmolLM2-135M-Instruct",
    },
    "smolvlm-500m": {
        "repo_id": "HuggingFaceTB/SmolVLM-500M-Instruct",
        "revision": "753c1752602b5e739af7a7fa6947a635051897a3",
        "license": "apache-2.0",
        "language_model": "SmolLM2-360M-Instruct",
    },
}
# Weights and processor files only; the repos also hold ONNX exports we never use.
ALLOW_PATTERNS = ["*.json", "merges.txt", "model.safetensors"]

SHORT_ANSWER = "Answer the question using a single word or phrase."
CAPTION_INSTRUCTION = "Provide a one-sentence caption for the provided image."
# Multiple choice: SmolVLM's own reply to these prompts starts "Answer: B", and
# ours reads the letter after "Answer:", so the letter is read after this cue.
ANSWER_CUE = " Answer:"
# Smaller than ours (64): a SmolVLM row is ~900-1,150 tokens and 13-17 image views.
BATCH_SIZE = 16
# Image preprocessing is ~0.2 s per image on one CPU core (resize to 2048 px,
# 512 px crops), as slow as the GPU work, so worker processes do it.
MAX_WORKERS = 15

# ---------------------------------------------------------------------------
# 1. Model, processor and prompts
# ---------------------------------------------------------------------------


@dataclass
class External:
    name: str
    model: torch.nn.Module
    processor: object
    device: torch.device
    workers: int = 0

    @property
    def tokenizer(self):
        return self.processor.tokenizer


def run_id(name: str, plain: bool) -> str:
    return f"ext_{name}" + ("-plain" if plain else "")


def weights_dir(name: str, local_only: bool = True) -> Path:
    """The pinned snapshot in the HF cache. With local_only=False this downloads it (setup only)."""
    from huggingface_hub import snapshot_download

    spec = EXTERNAL[name]
    return Path(
        snapshot_download(
            spec["repo_id"],
            revision=spec["revision"],
            allow_patterns=ALLOW_PATTERNS,
            local_files_only=local_only,
        )
    )


def load_external(name: str, device: torch.device, folder: Path | None = None) -> External:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    folder = folder or weights_dir(name)
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(folder, local_files_only=True, dtype=dtype)
    workers = min(MAX_WORKERS, (os.cpu_count() or 1) - 1) if device.type == "cuda" else 0
    return External(name, model.to(device).eval(), processor, device, workers)


def chat_prompt(processor, text: str) -> str:
    """One user turn with the image first, then the generation cue "Assistant:"."""
    content = [{"type": "image"}, {"type": "text", "text": text}]
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, add_generation_prompt=True)


def short_answer_text(question: str, plain: bool) -> str:
    return question if plain else f"{question}\n{SHORT_ANSWER}"


def caption_text(plain: bool) -> str:
    return ev.COCO_PROMPT if plain else CAPTION_INSTRUCTION


def to_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def first_line(text: str) -> str:
    """The answer up to the first newline, stripped: our stop rule, applied to decoded text."""
    return text.strip().split("\n")[0].strip()


# ---------------------------------------------------------------------------
# 2. Batched inputs, generation and letter picking
# ---------------------------------------------------------------------------


class Collate:
    """items -> processor tensors. A class, not a closure, so worker processes can pickle it.

    padding_side: "left" for generation (new tokens follow every row's prompt
    directly), "right" for one forward (each row's last real position is read
    out, as track_b_eval.last_logits does). `cue` is appended after
    "Assistant:", e.g. " Answer: (" for CV-Bench.
    """

    def __init__(self, processor, padding_side: str, cue: str = ""):
        self.processor, self.padding_side, self.cue = processor, padding_side, cue

    def __call__(self, items: list[dict]):
        self.processor.tokenizer.padding_side = self.padding_side
        prompts = [chat_prompt(self.processor, it["text"]) + self.cue for it in items]
        images = [[to_image(it["image"])] for it in items]
        return self.processor(text=prompts, images=images, padding=True, return_tensors="pt")


def batches(ext: External, items: list[dict], collate: Collate):
    """Processor outputs for consecutive chunks of BATCH_SIZE items, in order, on the device."""
    loader = torch.utils.data.DataLoader(
        items, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate, num_workers=ext.workers
    )
    dtype = next(ext.model.parameters()).dtype
    for inputs in loader:
        inputs = inputs.to(ext.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        yield inputs


@torch.inference_mode()
def generate(ext: External, items: list[dict], max_new: int) -> list[str]:
    """Greedy answers for items with `text` and `image` (bytes); stops at end of turn or "\\n"."""
    tok = ext.tokenizer
    end_of_turn = tok.convert_tokens_to_ids("<end_of_utterance>")
    stop = [end_of_turn, *tok("\n", add_special_tokens=False)["input_ids"]]
    out = []
    for inputs in batches(ext, items, Collate(ext.processor, "left")):
        ids = ext.model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            num_beams=1,
            eos_token_id=stop,
            pad_token_id=tok.pad_token_id,
        )
        new = ids[:, inputs["input_ids"].shape[1] :]
        out += [first_line(t) for t in tok.batch_decode(new, skip_special_tokens=True)]
    return out


@torch.inference_mode()
def pick_letters(ext: External, items: list[dict], prefix: str) -> list[str]:
    """For items with `text`, `image` and `letters`: the letter whose token the
    model ranks highest right after "Assistant:" + ANSWER_CUE + prefix
    (" (" for CV-Bench, "" for MMBench), as track_b_eval.pick_letters reads it
    after "Answer:" + prefix."""
    letter_ids = {x: ev.letter_token(ext.tokenizer, x, prefix) for x in "ABCDEF"}
    out = []
    for start, inputs in zip(
        range(0, len(items), BATCH_SIZE),
        batches(ext, items, Collate(ext.processor, "right", ANSWER_CUE + prefix)),
        strict=True,
    ):
        logits = ext.model(**inputs).logits
        last = inputs["attention_mask"].sum(1) - 1
        rows = logits[torch.arange(len(last), device=last.device), last].float()
        for row, it in zip(rows, items[start : start + BATCH_SIZE], strict=True):
            ids = [letter_ids[x] for x in it["letters"]]
            out.append(it["letters"][int(row[ids].argmax())])
    return out


class TextOnlyLM(torch.nn.Module):
    """The VLM with no image, called the way text_only_eval.continuation_logprobs
    calls our LM: lm(input_ids=..., use_sdpa=True) -> logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, use_sdpa: bool = True):
        return self.model(input_ids=input_ids).logits


# ---------------------------------------------------------------------------
# 3. Tasks. Each mirrors the track_b_eval.py function of the same name and
#    returns (metrics, predictions) with the same keys.
# ---------------------------------------------------------------------------


def cv_bench(ext, limit, pipeline_cfg, plain):
    cols = ["idx", "type", "task", "image", "prompt", "answer"]
    rows = list(ev.parquet_rows(pipeline_cfg["eval_sets"]["cv_bench_parquet"], cols))[:limit]
    items = [
        {"text": r["prompt"], "image": evalsets.image_bytes(r["image"]),
         "letters": re.findall(r"\(([A-F])\)", r["prompt"])}
        for r in rows
    ]  # fmt: skip
    letters = pick_letters(ext, items, prefix=" (")
    letters_only = pick_letters(ext, items, prefix="")  # docstring, difference 4
    predictions = [
        {"image_id": f"cv_bench/{r['type']}/{r['idx']}", "type": r["type"], "task": r["task"],
         "question": r["prompt"], "prediction": f"({x})", "reference": r["answer"],
         "correct": f"({x})" == r["answer"],
         "prediction_letter_only": f"({y})", "correct_letter_only": f"({y})" == r["answer"]}
        for r, x, y in zip(rows, letters, letters_only, strict=True)
    ]  # fmt: skip

    def accuracy(key: str) -> tuple[float | None, dict]:
        by_type = {
            t: ev.mean([p[key] for p in predictions if p["type"] == t]) for t in ("2D", "3D")
        }
        return ev.mean([v for v in by_type.values() if v is not None]), by_type

    headline, by_type = accuracy("correct")
    letter_only, _ = accuracy("correct_letter_only")
    return {
        "cv_bench_accuracy": headline,
        "accuracy_2d": by_type["2D"],
        "accuracy_3d": by_type["3D"],
        "cv_bench_accuracy_letter_only": letter_only,
        "questions": len(predictions),
    }, predictions


def coco_captions(ext, limit, pipeline_cfg, plain):
    images = ev.coco_val_images(pipeline_cfg)
    rows = [images[i] for i in sorted(images)][: limit or ev.COCO_IMAGES]
    text = caption_text(plain)
    captions = generate(ext, [{"text": text, "image": r["bytes"]} for r in rows], ev.CAPTION_TOKENS)
    predictions = [
        {"image_id": r["source_id"], "question": text, "prediction": c,
         "reference": r["captions"][0], "references": r["captions"]}
        for r, c in zip(rows, captions, strict=True)
    ]  # fmt: skip
    return {"cider": ev.cider(predictions), "images": len(predictions)}, predictions


def mmbench(ext, limit, pipeline_cfg, plain):
    cols = ["index", "question", "hint", "A", "B", "C", "D", "answer", "category", "image"]
    rows = list(ev.parquet_rows(pipeline_cfg["eval_sets"]["mmbench_parquet"], cols))[:limit]
    items, keys, first = [], [], {}
    for r in rows:
        first[r["index"]] = len(items)  # rotation 0 of this question
        options = [r[k] for k in "ABCD" if r[k] not in (None, "nan")]
        answer = "ABCD".index(r["answer"])
        image = evalsets.image_bytes(r["image"])
        for shift in range(len(options)):  # CircularEval: every rotation of the options
            rotated = options[shift:] + options[:shift]
            items.append({"text": ev.mmbench_prompt(r, rotated), "image": image,
                          "letters": list("ABCD"[: len(options)])})  # fmt: skip
            keys.append((r["index"], "ABCD"[(answer - shift) % len(options)]))
    letters = pick_letters(ext, items, prefix="")
    by_question: dict = {}
    for (index, gold), pred in zip(keys, letters, strict=True):
        by_question.setdefault(index, []).append(pred == gold)
    predictions = []
    for r in rows:
        i = first[r["index"]]
        predictions.append(
            {"image_id": f"mmbench_dev/{r['index']}", "category": r["category"],
             "question": items[i]["text"], "prediction": letters[i],
             "reference": r["answer"], "circular_correct": all(by_question[r["index"]]),
             "rotations": len(by_question[r["index"]])}
        )  # fmt: skip
    return {
        "mmbench_circular_accuracy": ev.mean([p["circular_correct"] for p in predictions]),
        "mmbench_vanilla_accuracy": ev.mean(
            [p["prediction"] == p["reference"] for p in predictions]
        ),
        "questions": len(predictions),
        "forwards": len(items),
    }, predictions


def short_answers(ext, rows, images, max_new, plain):
    items = [
        {"text": short_answer_text(r["question"], plain), "image": images[r["image_id"]]["bytes"]}
        for r in rows
    ]
    return generate(ext, items, max_new)


def vqav2(ext, limit, pipeline_cfg, plain):
    rows = ev.read_manifest(pipeline_cfg, "vqav2")[:limit]
    images = ev.coco_val_images(pipeline_cfg, {r["image_id"] for r in rows})
    rows = [r for r in rows if r["image_id"] in images]
    answers = short_answers(ext, rows, images, ev.SHORT_ANSWER_TOKENS, plain)
    predictions = [
        {"image_id": r["image_id"], "question_id": r["question_id"], "question": r["question"],
         "prediction": a, "reference": r["multiple_choice_answer"],
         "answer_type": r["answer_type"], "accuracy": ev.vqa_accuracy(a, r["answers"])}
        for r, a in zip(rows, answers, strict=True)
    ]  # fmt: skip
    by_type = {
        t: ev.mean([p["accuracy"] for p in predictions if p["answer_type"] == t])
        for t in sorted({p["answer_type"] for p in predictions})
    }
    return {
        "vqav2_accuracy": ev.mean([p["accuracy"] for p in predictions]),
        "by_answer_type": by_type,
        "questions": len(predictions),
    }, predictions


def textvqa(ext, limit, pipeline_cfg, plain):
    rows = ev.read_manifest(pipeline_cfg, "textvqa_val")[:limit]
    path = f"{pipeline_cfg['catalog']['dir']}/textvqa_val.parquet"
    # Catalog image keys are open_images/<TextVQA image_id>.
    images = {k.split("/")[-1]: v for k, v in ev.catalog_images(path).items()}
    missing = sum(r["image_id"] not in images for r in rows)
    rows = [r for r in rows if r["image_id"] in images]
    answers = short_answers(ext, rows, images, ev.SHORT_ANSWER_TOKENS, plain)
    predictions = [
        {"image_id": r["image_id"], "question_id": r["question_id"], "question": r["question"],
         "prediction": a, "reference": r["answers"][0], "accuracy": ev.vqa_accuracy(a, r["answers"])}
        for r, a in zip(rows, answers, strict=True)
    ]  # fmt: skip
    return {
        "textvqa_accuracy": ev.mean([p["accuracy"] for p in predictions]),
        "questions": len(predictions),
        "questions_without_image": missing,
    }, predictions


def chartqa(ext, limit, pipeline_cfg, plain):
    cols = ["image", "query", "label", "human_or_machine"]
    rows = list(ev.parquet_rows(pipeline_cfg["eval_sets"]["chartqa_parquet"], cols))[:limit]
    items = [
        {"text": short_answer_text(r["query"], plain), "image": evalsets.image_bytes(r["image"])}
        for r in rows
    ]
    answers = generate(ext, items, ev.CHART_ANSWER_TOKENS)
    predictions = []
    for i, (r, a) in enumerate(zip(rows, answers, strict=True)):
        label = r["label"][0] if isinstance(r["label"], list) else r["label"]
        predictions.append(
            {"image_id": f"chartqa_test/{i}", "question": r["query"], "prediction": a,
             "reference": label, "split": "human" if r["human_or_machine"] == 0 else "augmented",
             "correct": ev.relaxed_match(a, label)}
        )  # fmt: skip
    by_split = {
        s: ev.mean([p["correct"] for p in predictions if p["split"] == s])
        for s in ("human", "augmented")
    }
    present = [v for v in by_split.values() if v is not None]
    return {
        "chartqa_relaxed_accuracy": ev.mean(present),
        "accuracy_human": by_split["human"],
        "accuracy_augmented": by_split["augmented"],
        "questions": len(predictions),
    }, predictions


def synth_pages(ext, limit, pipeline_cfg, plain, path=None):
    pages = pq.read_table(path or ev.synth_pages_path(pipeline_cfg)).to_pylist()
    questions = [(page, q, a, kind) for page in pages for q, a, kind in json.loads(page["qa"])]
    questions = questions[:limit]
    items = [{"text": short_answer_text(q, plain), "image": page["image"]}
             for page, q, _, _ in questions]  # fmt: skip
    answers = generate(ext, items, ev.FIELD_ANSWER_TOKENS)
    predictions = [
        {"image_id": page["id"], "family": page["family"], "unseen_family": page["unseen_family"],
         "kind": kind, "question": q, "prediction": p, "reference": a,
         "correct": ev.exact_match(p, a)}
        for (page, q, a, kind), p in zip(questions, answers, strict=True)
    ]  # fmt: skip

    def accuracy_by(key) -> dict:
        groups = sorted({key(p) for p in predictions})
        return {g: ev.mean([p["correct"] for p in predictions if key(p) == g]) for g in groups}

    by_split = accuracy_by(lambda p: "unseen" if p["unseen_family"] else "seen")
    return {
        "synth_pages_exact_match": ev.mean([p["correct"] for p in predictions]),
        "accuracy_seen_families": by_split.get("seen"),
        "accuracy_unseen_families": by_split.get("unseen"),
        "by_kind": accuracy_by(lambda p: p["kind"]),
        "by_family": accuracy_by(lambda p: p["family"]),
        "pages": len({p["image_id"] for p in predictions}),
        "questions": len(predictions),
    }, predictions


def synth_pages_hires(ext, limit, pipeline_cfg, plain):
    """synth_pages on the 1536 px copies of the held-out pages (track_b_eval.synth_pages_hires)."""
    path = pipeline_cfg.get("eval_sets", {}).get("synth_pages_hires_parquet", ev.SYNTH_PAGES_HIRES)
    return synth_pages(ext, limit, pipeline_cfg, plain, path)


def synth_charts(ext, limit, pipeline_cfg, plain):
    """Held-out synthetic charts and tables, scored as track_b_eval.synth_charts."""
    charts = pq.read_table(ev.synth_charts_path(pipeline_cfg)).to_pylist()
    questions = [(c, q, a, kind) for c in charts for q, a, kind in json.loads(c["qa"])][:limit]
    items = [{"text": short_answer_text(q, plain), "image": c["image"]}
             for c, q, _, _ in questions]  # fmt: skip
    answers = generate(ext, items, ev.CHART_ANSWER_TOKENS)
    predictions = [
        {"image_id": c["id"], "family": c["family"], "unseen_family": c["unseen_family"],
         "labeled": c["labeled"], "kind": kind, "question": q, "prediction": p, "reference": a,
         "correct": ev.exact_match(p, a), "relaxed_correct": ev.relaxed_match(p, a)}
        for (c, q, a, kind), p in zip(questions, answers, strict=True)
    ]  # fmt: skip

    def by(key, field="correct") -> dict:
        groups = sorted({key(p) for p in predictions})
        return {g: ev.mean([p[field] for p in predictions if key(p) == g]) for g in groups}

    def split(p: dict) -> str:
        return "unseen" if p["unseen_family"] else "seen"

    return {
        "synth_charts_exact_match": ev.mean([p["correct"] for p in predictions]),
        "synth_charts_relaxed_accuracy": ev.mean([p["relaxed_correct"] for p in predictions]),
        "exact_by_split": by(split),
        "relaxed_by_split": by(split, "relaxed_correct"),
        "exact_by_kind": by(lambda p: p["kind"]),
        "relaxed_by_kind": by(lambda p: p["kind"], "relaxed_correct"),
        "exact_by_family": by(lambda p: p["family"]),
        "charts": len({p["image_id"] for p in predictions}),
        "questions": len(predictions),
    }, predictions


def text_only(ext, limit, pipeline_cfg, plain):
    """ARC-Easy and ARC-Challenge on the language model, no image (eval/text_only_eval.py)."""
    metrics, predictions = text_only_eval.evaluate_lm(
        TextOnlyLM(ext.model), ext.tokenizer, ext.device, limit
    )
    arc = text_only_eval.ARC
    metrics = {
        "benchmark": f"{arc['repo_id']}@{arc['revision'][:8]} test",
        "prompt": "Question: {question}\\nAnswer: {option}",
        **metrics,
    }
    return metrics, predictions


# ---------------------------------------------------------------------------
# 4. Run tasks and log them, as track_b_eval.evaluate does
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
    "text_only": text_only,
}


def write_meta(run_dir: Path, name: str, plain: bool) -> None:
    """meta.json names the weights; scripts/modal_train.py adds its `modal` cost block to it."""
    path = run_dir / "meta.json"
    if path.exists():
        return
    spec = EXTERNAL[name]
    meta = {"run_id": run_dir.name, "external_model": name, **spec,
            "prompt_style": "plain" if plain else "instruct"}  # fmt: skip
    path.write_text(json.dumps(meta, indent=2) + "\n")


def evaluate(
    name: str,
    task: str,
    limit: int | None = None,
    device_name: str = "auto",
    pipeline_config: str = ev.PIPELINE_CONFIG,
    runs_root: Path = Path("runs"),
    plain: bool = False,
    folder: Path | None = None,
) -> list[dict]:
    pipeline_cfg = load_config(pipeline_config)
    for built, (path_of, step) in ev.BUILT_SETS.items():
        # Same check as track_b_eval.evaluate, before the weights load.
        if task in (built, "all") and not Path(path_of(pipeline_cfg)).exists():
            raise SystemExit(f"{path_of(pipeline_cfg)} is missing; build it with "
                             f"`uv run modal run scripts/modal_pipeline.py --step {step}`")  # fmt: skip
    device = pick_device(device_name)
    ext = load_external(name, device, folder)
    run_dir = runs_root / run_id(name, plain)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_meta(run_dir, name, plain)
    spec = EXTERNAL[name]
    results = []
    for task_name in TASKS if task == "all" else [task]:
        start = time.time()
        metric, predictions = TASKS[task_name](ext, limit, pipeline_cfg, plain)
        result = {
            "task": task_name,
            "run_id": run_dir.name,
            "checkpoint_step": None,
            "model_revision": f"{spec['repo_id']}@{spec['revision']}",
            "prompt_style": "plain" if plain else "instruct",
            "limit": limit,  # not null means a partial eval: never a reported number
            "seed": None,  # greedy: deterministic up to kernel numerics
            "commit": git_commit(),
            "git_dirty": git_dirty(),
            "device": str(device),
            "seconds": round(time.time() - start, 1),
            **metric,
        }
        if task_name == "text_only":
            text_only_eval.write_outputs(run_dir, result, predictions)
        else:
            ev.write_task(run_dir, task_name, result, predictions)
        print(json.dumps(result), flush=True)
        results.append(result)
    return results


def fetch(name: str, local_dir: Path | None) -> None:
    """Setup step: the pinned snapshot into the HF cache, or into local_dir."""
    if local_dir is None:
        print(f"{name}: {weights_dir(name, local_only=False)}")
        return
    from huggingface_hub import snapshot_download

    spec = EXTERNAL[name]
    path = snapshot_download(spec["repo_id"], revision=spec["revision"],
                             allow_patterns=ALLOW_PATTERNS, local_dir=local_dir)  # fmt: skip
    print(f"{name}: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an external VLM with our harness.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", choices=sorted(EXTERNAL))
    which.add_argument("--fetch", choices=sorted(EXTERNAL), help="download the pinned weights")
    parser.add_argument(
        "--local-dir", type=Path, help="with --fetch: a folder instead of the cache"
    )
    parser.add_argument("--weights", type=Path, help="load from this folder instead of the cache")
    parser.add_argument("--task", choices=[*TASKS, "all"], default="all")
    parser.add_argument("--limit", type=int, help="first N items only (smoke checks)")
    parser.add_argument("--plain-prompts", action="store_true",
                        help="our exact question text, no answer-length instruction")  # fmt: skip
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pipeline-config", default=ev.PIPELINE_CONFIG)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.fetch:
        fetch(args.fetch, args.local_dir)
        return
    evaluate(args.model, args.task, args.limit, args.device, args.pipeline_config,
             args.runs_root, args.plain_prompts, args.weights)  # fmt: skip


if __name__ == "__main__":
    main()

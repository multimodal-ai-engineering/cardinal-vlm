"""Text-only eval: has vision-language training made the language model forget? Read top to bottom.

    # the pinned ARC files (setup step, the only network use)
    uv run python -m eval.text_only_eval --fetch

    # base SmolLM2-360M, then a Track B checkpoint with no image
    uv run python -m eval.text_only_eval --base
    uv run python -m eval.text_only_eval --run runs/train/<run_id>
    uv run python -m eval.text_only_eval --run runs/train/<run_id> --limit 50   # smoke

On Modal: `modal run scripts/modal_text_eval.py --base` or `--eval-run <run_id>`.

What it compares
- (a) base SmolLM2-360M at the pinned revision (model/loaders.py), and
- (b) the language model inside a Track B checkpoint, given text only.
We compare against the base model, not SmolLM2-360M-Instruct. Track B stage 1
loads the base weights (train/train.py:build_model, init "pretrained"), so the
base model is the exact starting point: any drop from it is forgetting. Our
fine-tunes never use the Instruct chat template either; they use the plain
"Question: ...\\nAnswer: ..." format below, which the base model also reads
without special tokens.

Benchmark: ARC-Easy (2,376 questions) and ARC-Challenge (1,172), test splits,
allenai/ai2_arc at a pinned revision, CC BY-SA 4.0 (LICENSES.md,
docs/eval_sets.md). Grade-school science, four options in most questions.
HellaSwag was the other candidate; its source repository is blocked on GitHub
by a DMCA notice from wikiHow (2026-09-14), so it is left out.

Scoring is by log-likelihood, the lm-evaluation-harness ARC setup:

    context      "Question: {question}\\nAnswer:"
    continuation " {option text}"        one per option

- acc: the option with the highest summed log-probability of its tokens.
- acc_norm: the same, divided by the option's length in characters (as the
  harness does), so longer options are not penalized for having more tokens.
Context and continuation are tokenized separately and concatenated, the way
pipeline/pack.py builds training rows, so the token boundary is exact.

Output, as eval/track_b_eval.py does it: eval_text_only.json (metrics, counts,
commit, checkpoint step), eval_text_only_predictions.jsonl (every question)
and eval_text_only_samples.json (the first 20) in the output folder: the run
directory for a checkpoint, runs/text_only/<base id>/ for the base model.
Full evals (no --limit) are appended to runs/text_only_evals.jsonl by the
Modal launcher, once per (run, task, checkpoint step).
"""

import argparse
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

TASK = "text_only"
BATCH_SIZE = 64
SAMPLES = 20

# allenai/ai2_arc, checked 2026-11-30 on the Hub API. A moved `main` cannot change results.
ARC = {
    "repo_id": "allenai/ai2_arc",
    "revision": "210d026faf9955653af8916fad021475a3f00453",
    "files": {
        "arc_easy": "ARC-Easy/test-00000-of-00001.parquet",
        "arc_challenge": "ARC-Challenge/test-00000-of-00001.parquet",
    },
}

# ---------------------------------------------------------------------------
# 1. Data: pinned ARC parquet files from the local HF cache
# ---------------------------------------------------------------------------


def arc_path(name: str, local_only: bool = True) -> Path:
    """Path of one cached ARC file. With local_only=False this downloads it (setup only)."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            ARC["repo_id"],
            ARC["files"][name],
            repo_type="dataset",
            revision=ARC["revision"],
            local_files_only=local_only,
        )
    )


def load_questions(name: str, limit: int | None = None) -> list[dict]:
    """Rows with id, question, options (texts), labels and the gold index."""
    rows = pq.read_table(arc_path(name)).to_pylist()[:limit]
    out = []
    for r in rows:
        labels = list(r["choices"]["label"])
        out.append({
            "id": r["id"],
            "question": r["question"],
            "options": list(r["choices"]["text"]),
            "labels": labels,
            # A few ARC rows use 1-4 instead of A-D; the key matches its own labels.
            "gold": labels.index(r["answerKey"]),
        })  # fmt: skip
    return out


# ---------------------------------------------------------------------------
# 2. Log-likelihood of a continuation
# ---------------------------------------------------------------------------


def encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


@torch.inference_mode()
def continuation_logprobs(lm, pairs: list[tuple[list[int], list[int]]], pad_id: int, device):
    """Summed log-probability of each continuation given its context.

    pairs: (context ids, continuation ids). Rows are right-padded; the causal
    mask hides the padding from every real token. Position t predicts token
    t + 1, so the continuation's tokens are scored by the logits one step before.
    """
    seqs = [ctx + cont for ctx, cont in pairs]
    ids = torch.full((len(seqs), max(map(len, seqs))), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    with autocast:
        logits = lm(input_ids=ids.to(device), use_sdpa=True)
    logprobs = logits.float().log_softmax(-1)
    out = []
    for i, (ctx, cont) in enumerate(pairs):
        positions = torch.arange(len(ctx) - 1, len(ctx) + len(cont) - 1, device=device)
        targets = torch.tensor(cont, device=device)
        out.append(float(logprobs[i, positions, targets].sum()))
    return out


def score_questions(lm, tokenizer, device, questions: list[dict]) -> list[dict]:
    """One prediction per question: acc and acc_norm choices."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    pairs, owners = [], []
    for qi, q in enumerate(questions):
        context = encode(tokenizer, f"Question: {q['question']}\nAnswer:")
        for option in q["options"]:
            pairs.append((context, encode(tokenizer, f" {option}")))
            owners.append(qi)
    scores = []
    for start in range(0, len(pairs), BATCH_SIZE):
        scores += continuation_logprobs(lm, pairs[start : start + BATCH_SIZE], pad, device)

    per_question: list[list[float]] = [[] for _ in questions]
    for qi, s in zip(owners, scores, strict=True):
        per_question[qi].append(s)
    predictions = []
    for q, option_scores in zip(questions, per_question, strict=True):
        lengths = [len(f" {o}") for o in q["options"]]
        normed = [s / n for s, n in zip(option_scores, lengths, strict=True)]
        pick = max(range(len(option_scores)), key=option_scores.__getitem__)
        pick_norm = max(range(len(normed)), key=normed.__getitem__)
        predictions.append({
            "id": q["id"], "question": q["question"],
            "prediction": q["labels"][pick_norm], "reference": q["labels"][q["gold"]],
            "correct": pick == q["gold"], "correct_norm": pick_norm == q["gold"],
            "logprobs": [round(s, 4) for s in option_scores],
        })  # fmt: skip
    return predictions


def mean(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def evaluate_lm(lm, tokenizer, device, limit: int | None = None) -> tuple[dict, list[dict]]:
    """Metrics per ARC set and their mean, plus every prediction."""
    metrics, predictions = {}, []
    for name in ARC["files"]:
        preds = score_questions(lm, tokenizer, device, load_questions(name, limit))
        metrics[f"{name}_acc"] = mean(p["correct"] for p in preds)
        metrics[f"{name}_acc_norm"] = mean(p["correct_norm"] for p in preds)
        metrics[f"{name}_questions"] = len(preds)
        predictions += [p | {"set": name} for p in preds]
    # Headline: mean acc_norm over the two sets (each set weighted equally).
    metrics["arc_mean_acc_norm"] = mean(metrics[f"{n}_acc_norm"] for n in ARC["files"])
    return metrics, predictions


# ---------------------------------------------------------------------------
# 3. Models: base SmolLM2-360M or a Track B checkpoint's language model
# ---------------------------------------------------------------------------


def base_run_id() -> str:
    from model.loaders import SMOLLM2_360M_WEIGHTS

    return f"smollm2-360m-base@{SMOLLM2_360M_WEIGHTS['revision'][:8]}"


def base_out_dir(root: Path) -> Path:
    return root / base_run_id().replace("@", "-")


def load_base(device):
    """Base SmolLM2-360M and its tokenizer, both at the pinned revision, from the local cache."""
    from model.loaders import pretrained_lm
    from pipeline import pack

    lm = pretrained_lm("360M").to(device).eval()
    return lm, pack.load_tokenizer("smollm2"), base_run_id(), None


def load_checkpoint_lm(run_dir: Path, device):
    """The LM of a Track B run. With no image in the input the VLM is exactly this LM."""
    from eval.track_b_eval import load_run

    model, _, tokenizer, step = load_run(run_dir, device)
    return model.lm, tokenizer, run_dir.name, step


# ---------------------------------------------------------------------------
# 4. Run and log, in eval/track_b_eval.py's format
# ---------------------------------------------------------------------------


def write_outputs(out_dir: Path, result: dict, predictions: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"eval_{TASK}.json").write_text(json.dumps(result, indent=2) + "\n")
    with open(out_dir / f"eval_{TASK}_predictions.jsonl", "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in predictions)
    keep = ("id", "question", "prediction", "reference")
    samples = [{k: p.get(k) for k in keep} for p in predictions[:SAMPLES]]
    (out_dir / f"eval_{TASK}_samples.json").write_text(json.dumps(samples, indent=2) + "\n")


def evaluate(
    run_dir: Path | None,
    limit: int | None = None,
    device_name: str = "auto",
    base_out: Path = Path("runs/text_only"),
) -> dict:
    from pipeline.common import git_commit
    from train.train import git_dirty, pick_device

    device = pick_device(device_name)
    if run_dir is None:
        lm, tokenizer, run_id, step = load_base(device)
        out_dir = base_out_dir(base_out)
    else:
        lm, tokenizer, run_id, step = load_checkpoint_lm(run_dir, device)
        out_dir = run_dir
    start = time.time()
    metrics, predictions = evaluate_lm(lm, tokenizer, device, limit)
    result = {
        "task": TASK,
        "run_id": run_id,
        "checkpoint_step": step,
        "limit": limit,  # not null means a partial eval: never a reported number
        "benchmark": f"{ARC['repo_id']}@{ARC['revision'][:8]} test",
        "prompt": "Question: {question}\\nAnswer: {option}",
        "seed": None,  # no sampling: the result is deterministic up to kernel numerics
        "commit": git_commit(),
        "git_dirty": git_dirty(),
        "device": str(device),
        "seconds": round(time.time() - start, 1),
        **metrics,
    }
    write_outputs(out_dir, result, predictions)
    print(json.dumps(result), flush=True)
    return result


def fetch() -> None:
    """Setup step: download the pinned ARC files into the HF cache."""
    for name in ARC["files"]:
        print(f"{name}: {arc_path(name, local_only=False)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Text-only eval (ARC) for forgetting checks.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--base", action="store_true", help="base SmolLM2-360M")
    which.add_argument("--run", help="a Track B run directory with checkpoint.pt")
    which.add_argument("--fetch", action="store_true", help="download the pinned ARC files")
    parser.add_argument("--limit", type=int, help="first N questions per set (smoke checks)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--base-out", default="runs/text_only",
                        help="output folder root for --base")  # fmt: skip
    args = parser.parse_args()
    if args.fetch:
        fetch()
        return
    run_dir = None if args.base else Path(args.run)
    evaluate(run_dir, args.limit, args.device, Path(args.base_out))


if __name__ == "__main__":
    main()

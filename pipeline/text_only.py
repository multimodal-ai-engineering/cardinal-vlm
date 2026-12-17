"""Text-only instruction rows for stage 3 (maintainer approval 2026-11-30).

Stage 3 trains the whole LM on tiled documents. Text-only rows keep its
text skills (measured by eval/text_only_eval.py). Sources and licenses:
docs/research/text_only_sources.md section 3 and LICENSES.md. All text is
written by people, except HelpSteer2's responses (NVIDIA in-house models,
released CC BY 4.0).

| source          | file                      | one row                                            |
| --------------- | ------------------------- | -------------------------------------------------- |
| text_dolly      | databricks-dolly-15k      | instruction (+ context) -> response                |
| text_oasst2     | oasst2 train + validation | an English tree's top-ranked path, all its turns   |
| text_helpsteer2 | HelpSteer2 train + val    | a prompt's most helpful response (all its turns)   |
| text_aya        | aya_dataset train         | English inputs -> targets                          |
| text_gsm8k      | gsm8k main train          | question -> worked answer                          |

Every row follows the stage-table contract for rows without an image:
`sha256` null, turns in `qa` as [question, answer, group]. They skip the
image stages; pipeline/merge3.py decontaminates them against every eval text
(13-grams, ARC test included) before they enter `v_stage3_mix`.
"""

import gzip
import json
import re
from collections import Counter, defaultdict

import pyarrow.parquet as pq

from pipeline.catalog import write_catalog


def row(source: str, index: int, turns: list[list[str]], spec: dict) -> dict:
    return {
        "id": f"{source}/{index:07d}",
        "source": source,
        "source_id": index,
        "text": None,
        "captions": [],
        "qa": json.dumps([[q, a, source] for q, a in turns]),
        "license": spec["license"],
        "license_url": None,
        "url": f"hf://datasets/{spec['repo']}@{spec['revision']}",
        "sha256": None,
        "image_key": None,
        "image_shard": None,
    }


def read_jsonl(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def read_parquet(paths: list[str]) -> list[dict]:
    return [r for p in paths for r in pq.read_table(p).to_pylist()]


# ---------------------------------------------------------------------------
# One function per source: file paths in, list of turn lists out.
# ---------------------------------------------------------------------------


def dolly(paths: list[str]) -> list[list[list[str]]]:
    out = []
    for r in read_jsonl(paths[0]):
        question = r["instruction"].strip()
        if r["context"].strip():
            question += "\n\n" + r["context"].strip()
        out.append([[question, r["response"].strip()]])
    return out


def best_child(children: list[dict]) -> dict | None:
    """The top-ranked reply (rank 0). An unranked reply counts only if it is the only one."""
    ranked = [c for c in children if c["rank"] is not None]
    if ranked:
        return min(ranked, key=lambda c: c["rank"])
    return children[0] if len(children) == 1 else None


def oasst2(paths: list[str]) -> list[list[list[str]]]:
    """Top-ranked path of each English tree, from the root prompt down."""
    messages = [
        m for m in read_parquet(paths)
        if m["lang"] == "en" and not m["deleted"] and m["review_result"] and not m["synthetic"]
    ]  # fmt: skip
    children = defaultdict(list)
    for m in messages:
        children[m["parent_id"]].append(m)
    out = []
    for root in sorted(children[None], key=lambda m: m["message_id"]):
        turns, prompt = [], root
        while prompt is not None and prompt["role"] == "prompter":
            reply = best_child(children[prompt["message_id"]])
            if reply is None:
                break
            turns.append([prompt["text"].strip(), reply["text"].strip()])
            prompt = best_child(children[reply["message_id"]])
        if turns:
            out.append(turns)
    return out


def helpsteer_turns(prompt: str, response: str) -> list[list[str]] | None:
    """Multi-turn prompts are joined with "<extra_id_1>User" / "<extra_id_1>Assistant"."""
    parts = prompt.split("<extra_id_1>")
    messages = [("User", parts[0])]
    for part in parts[1:]:
        speaker, _, text = part.partition("\n")
        messages.append((speaker.strip(), text))
    messages.append(("Assistant", response))
    speakers = [s for s, _ in messages]
    if speakers != ["User", "Assistant"] * (len(messages) // 2):
        return None  # an unexpected layout; skip rather than guess
    texts = [t.strip() for _, t in messages]
    return [[texts[i], texts[i + 1]] for i in range(0, len(texts), 2)]


def helpsteer2(paths: list[str]) -> list[list[list[str]]]:
    """Per prompt, the response rated most helpful (then most correct)."""
    by_prompt = defaultdict(list)
    for r in (r for p in paths for r in read_jsonl(p)):
        by_prompt[r["prompt"]].append(r)
    out = []
    for prompt in sorted(by_prompt):
        best = max(by_prompt[prompt], key=lambda r: (r["helpfulness"], r["correctness"]))
        turns = helpsteer_turns(prompt, best["response"])
        if turns:
            out.append(turns)
    return out


def aya(paths: list[str]) -> list[list[list[str]]]:
    return [
        [[r["inputs"].strip(), r["targets"].strip()]]
        for r in read_parquet(paths)
        if r["language_code"] == "eng"
    ]


def gsm8k(paths: list[str]) -> list[list[list[str]]]:
    """Calculator notes (<<48/2=24>>) removed; "#### 72" becomes a final sentence."""
    out = []
    for r in read_parquet(paths):
        work, _, final = r["answer"].partition("####")
        work = re.sub(r"<<[^>]*>>", "", work).strip()
        out.append([[r["question"].strip(), f"{work}\nThe answer is {final.strip()}."]])
    return out


BUILDERS = {"dolly": dolly, "oasst2": oasst2, "helpsteer2": helpsteer2, "aya": aya, "gsm8k": gsm8k}


def build(spec: dict, paths: list[str], out_path: str) -> dict:
    """Rows of one source, with empty turns dropped. Writes a catalog file."""
    conversations = BUILDERS[spec["kind"]](paths)
    rows, counts = [], Counter()
    for i, turns in enumerate(conversations):
        turns = [[q, a] for q, a in turns if q and a]
        if not turns:
            counts["rows_empty"] += 1
            continue
        rows.append(row(spec["name"], i, turns, spec))
        counts["turns"] += len(turns)
    write_catalog(rows, out_path)
    words = sorted(sum(len(f"{q} {a}".split()) for q, a, _ in json.loads(r["qa"])) for r in rows)
    return {
        "source": spec["name"],
        "rows": len(rows),
        **dict(counts),
        "words_p50": words[len(words) // 2] if words else 0,
        "words_p95": words[int(len(words) * 0.95)] if words else 0,
    }

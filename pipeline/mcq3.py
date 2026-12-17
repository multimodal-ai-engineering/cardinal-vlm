"""Multiple-choice rows for stage 3, built from approved stage-2 QA turns.

The stage-2 model never saw a question with lettered options, and it fails
the multiple-choice evals on format: CV-Bench Relation, Depth and Distance
sit at 50% chance with "(B)" predicted 61% of the time, and MMBench has a
strong "C" bias. These rows teach the format. They add no new source: each
one takes a short-answer turn from a stage-2 row (already license-filtered
and decontaminated by image) and turns it into a lettered question.

    stage-2 turn  "How many cubes are there?" -> "3"
    CV-Bench      "How many cubes are there? Select from the following choices.\\n(A) 4\\n(B) 3"
                  -> "(B)"
    MMBench       "How many cubes are there?\\nA. 4\\nB. 3\\nAnswer with the option's letter
                  from the given choices directly." -> "B"

The two prompt formats are those of eval/track_b_eval.py (CV-Bench's own
`prompt` column, and `mmbench_prompt`), chosen 50/50.

Options (all choices seeded, one generator per row):
- yes/no answers: two options, "yes" and "no".
- counts ("How many ...", a number): the answer and nearby numbers.
- everything else: answers to other questions of the same kind (same source
  group and the same first two words, e.g. "what color"), so distractors are
  plausible. Rows with no distinct distractor are skipped.
The correct option's position is uniform over the n options, so with n
options every letter is equally likely to be correct. Stats record the
letter distribution.

The same image keeps its source, so tiling follows the source as for any
other row; ids get the prefix `mc/`. pipeline/merge3.py runs the 13-gram
check against every eval text on these prompts.

Circular copies (v0.3, `circular_copies: k`). The v0.2 stage-3 model scores
1.8% on MMBench CircularEval: right on one ordering of the options, wrong
on another. CircularEval asks a question once per rotation of its options
and counts it only if every answer is right. With k > 0, each row also gets
up to k rotated copies (options[s:] + options[:s], the rotation the eval
uses), chosen at random among the n - 1 rotations, so the same question
appears with its answer under different letters. A copy is a separate row
(`mc/<row id>/rot<s>`), never a second turn of the same conversation, where
the model could copy its earlier answer. The copies reuse the row's image and
options: no new text beyond the order, and merge3's 13-gram check covers
them like every multiple-choice prompt.
"""

import json
import random
import re
from collections import Counter, defaultdict

CVBENCH_SUFFIX = "Select from the following choices."
MMBENCH_SUFFIX = "Answer with the option's letter from the given choices directly."  # = eval
LETTERS = "ABCDEF"
MAX_OPTIONS = {"cv_bench": 6, "mmbench": 4}  # MMBench rows have at most A-D


def clean(text: str) -> str:
    """First line only (drops stage-2 suffixes like "Short answer required."), no final period."""
    return text.strip().split("\n")[0].strip().rstrip(".").strip()


def answer_kind(question: str, answer: str) -> str:
    a = answer.lower()
    if a in ("yes", "no"):
        return "yes_no"
    if question.lower().startswith("how many") and a.isdigit():
        return "count"
    return "other"


def question_key(group: str, question: str) -> tuple[str, str]:
    """Questions of one kind share their source group and first two words."""
    return group, " ".join(re.findall(r"[a-z]+", question.lower())[:2])


def eligible_turns(
    rows: list[dict], groups: set, max_words: int
) -> list[tuple[dict, str, str, str]]:
    """(row, question, answer, group) for every short-answer turn of the chosen groups."""
    out = []
    for row in rows:
        for q, a, g in json.loads(row["qa"] or "[]"):
            q, a = clean(q), clean(a)
            if g in groups and q and a and len(a.split()) <= max_words:
                out.append((row, q, a, g))
    return out


def distractors(question: str, answer: str, kind: str, pool: list[str], n: int, rng) -> list[str]:
    if kind == "yes_no":
        return ["no" if answer.lower() == "yes" else "yes"]
    if kind == "count":
        c = int(answer)
        near = [str(x) for x in range(max(0, c - 3), c + 4) if x != c]
        return rng.sample(near, min(n - 1, len(near)))
    seen, out = {answer.lower()}, []
    for other in rng.sample(pool, min(len(pool), 50)):
        if other.lower() not in seen:
            seen.add(other.lower())
            out.append(other)
        if len(out) == n - 1:
            break
    return out


def format_prompt(question: str, options: list[str], style: str) -> str:
    if style == "cv_bench":
        lines = [f"({LETTERS[i]}) {opt}" for i, opt in enumerate(options)]
        return "\n".join([f"{question} {CVBENCH_SUFFIX}", *lines])
    lines = [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options)]
    return "\n".join([question, *lines, MMBENCH_SUFFIX])


def rotate(options: list[str], position: int, shift: int) -> tuple[list[str], int]:
    """Options rotated left by `shift`, and where the correct one moved."""
    n = len(options)
    return options[shift:] + options[:shift], (position - shift) % n


def mc_row(row: dict, row_id: str, question: str, options: list[str], position: int, style: str):
    letter = LETTERS[position]
    answer = f"({letter})" if style == "cv_bench" else letter
    prompt = format_prompt(question, options, style)
    return row | {"id": row_id, "text": None, "captions": [],
                  "qa": json.dumps([[prompt, answer, "mc"]])}  # fmt: skip


def correct_letter(row: dict) -> str:
    """The letter of a multiple-choice row's answer: "(B)" or "B" -> "B"."""
    return json.loads(row["qa"])[0][1].strip("()")


def build(rows: list[dict], mcfg: dict, seed: int) -> tuple[list[dict], dict]:
    """About `sum(quotas)` rows, one multiple-choice turn each. Returns (rows, stats)."""
    quotas = mcfg["quotas"]
    turns = eligible_turns(rows, set(quotas), mcfg["max_answer_words"])
    pools = defaultdict(list)  # question kind -> answers, for distractors
    for _, q, a, g in turns:
        if answer_kind(q, a) == "other":
            pools[question_key(g, q)].append(a)

    by_group = defaultdict(list)
    for t in turns:
        by_group[t[3]].append(t)
    out, counts = [], Counter()
    used_rows = set()
    for group in sorted(quotas):
        candidates = by_group[group]
        random.Random(f"{seed}/{group}").shuffle(candidates)
        taken = 0
        for row, q, a, g in candidates:
            if taken == quotas[group]:
                break
            if row["id"] in used_rows:
                continue  # one multiple-choice turn per image
            rng = random.Random(f"{seed}/mc/{row['id']}")
            style = rng.choice(["cv_bench", "mmbench"])
            kind = answer_kind(q, a)
            n = 2 if kind == "yes_no" else rng.randint(2, MAX_OPTIONS[style])
            wrong = distractors(q, a, kind, pools[question_key(g, q)], n, rng)
            if not wrong:
                counts["skipped_no_distractor"] += 1
                continue
            options = [*wrong]
            position = rng.randrange(len(options) + 1)  # uniform over the n positions
            options.insert(position, a)
            letter = LETTERS[position]
            out.append(mc_row(row, f"mc/{row['id']}", q, options, position, style))
            shifts = list(range(1, len(options)))
            n_copies = min(len(shifts), mcfg.get("circular_copies", 0))
            for shift in sorted(rng.sample(shifts, n_copies)):
                rotated, moved = rotate(options, position, shift)
                out.append(mc_row(row, f"mc/{row['id']}/rot{shift}", q, rotated, moved, style))
                counts["circular_copies"] += 1
                counts[f"correct_letter/{LETTERS[moved]}"] += 1
            used_rows.add(row["id"])
            taken += 1
            counts[f"style/{style}"] += 1
            counts[f"kind/{kind}"] += 1
            counts[f"options/{len(options)}"] += 1
            counts[f"correct_letter/{letter}"] += 1
            counts[f"correct_letter_by_options/{len(options)}/{letter}"] += 1
        counts[f"group/{group}"] = taken
    return out, {"rows": len(out), "eligible_turns": len(turns), **dict(sorted(counts.items()))}

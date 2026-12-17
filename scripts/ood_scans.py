"""Out-of-distribution scans: 12 hand-made scanned pages, scored on a local model.

A check that sits outside every training set. Six short documents (invoice,
receipt, memo, form, train timetable, parking notice), each drawn at two text
sizes on a white letter page at ~100 dpi and saved as an image-only PDF (no
text layer), so `cardinal read` renders it and reads it through the vision
encoder. Each page has three questions with known answers.

These pages are kept out of training: pipeline/synth_pages.py draws its own
values, and tests/test_synth_pages.py checks that the names below are not in
its lists. Use them to see whether a checkpoint reads digits exactly
(312, 2041, 08:15) on a layout it never saw.

    # render the 12 PDFs and qa.json
    uv run python scripts/ood_scans.py --out /tmp/ood_scans
    # and score a local model folder (checkpoint.pt + tokenizer files)
    uv run python scripts/ood_scans.py --out /tmp/ood_scans --model <model folder>

Scores, per question: `contains` (the reference appears in the answer,
case-insensitive; the check used on 2026-12-02) and `exact` (equal after
eval/track_b_eval.py's normalize_exact). Results go to <out>/results.json.
The model folder is read only; nothing is downloaded.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `pipeline`

FONT = Path(__file__).resolve().parent.parent / "cardinal" / "data" / "fonts" / "DejaVuSans.ttf"
PAGE_SIZE = (850, 1100)  # US letter at 100 dpi
TEXT_SIZES = (40, 28)  # large and medium print

# name -> (lines, [(question, answer)])
PAGES = {
    "invoice": (
        [
            "INVOICE 2041",
            "Customer: Example Bakery",
            "Item: 40 loaves of bread",
            "Total due: 312 dollars",
            "Due date: January 15",
        ],
        [
            ("What is the total due?", "312"),
            ("What is the invoice number?", "2041"),
            ("When is it due?", "January 15"),
        ],
    ),
    "receipt": (
        ["CORNER GROCERY", "Milk 2.49", "Eggs 3.10", "Apples 4.75", "TOTAL 10.34", "Paid by card"],
        [
            ("What is the total?", "10.34"),
            ("How much are the eggs?", "3.10"),
            ("What is the name of the store?", "corner grocery"),
        ],
    ),
    "memo": (
        [
            "MEMO",
            "To: All staff",
            "From: Facilities",
            "Subject: Office closed Friday",
            "The office will be closed on Friday for repairs.",
        ],
        [
            ("Who is the memo from?", "facilities"),
            ("What is the subject?", "office closed friday"),
            ("Why is the office closed?", "repairs"),
        ],
    ),
    "form": (
        ["REGISTRATION FORM", "Name: Jordan Lee", "City: Denver", "Age: 34", "Membership: Gold"],
        [
            ("What city is listed?", "denver"),
            ("What is the age?", "34"),
            ("What membership level is it?", "gold"),
        ],
    ),
    "schedule": (
        ["TRAIN TIMETABLE", "Route 7 to Harbor", "Departs 08:15", "Arrives 09:40", "Platform 3"],
        [
            ("What time does it depart?", "08:15"),
            ("What platform?", "3"),
            ("What is the route number?", "7"),
        ],
    ),
    "notice": (
        [
            "PARKING NOTICE",
            "Lot B closes at 10 PM",
            "Permit fee: 45 dollars per month",
            "Contact: front desk",
        ],
        [
            ("When does lot B close?", "10 pm"),
            ("What is the permit fee?", "45"),
            ("Which lot is mentioned?", "b"),
        ],
    ),
}


def page_image(lines: list[str], size: int) -> Image.Image:
    """One white letter page with `lines` in black at `size` px."""
    image = Image.new("RGB", PAGE_SIZE, "white")
    pen = ImageDraw.Draw(image)
    y = 80
    for i, line in enumerate(lines):
        # The first line is the heading, 8 px larger.
        font = ImageFont.truetype(str(FONT), size + (8 if i == 0 else 0))
        pen.text((70, y), line, fill="black", font=font)
        y += int(size * 2.0)
    return image


def render(out: Path) -> dict:
    """Write <name>_<size>.pdf for every page and size, and qa.json. Returns the qa map."""
    out.mkdir(parents=True, exist_ok=True)
    qa = {}
    for name, (lines, questions) in PAGES.items():
        for size in TEXT_SIZES:
            key = f"{name}_{size}"
            page_image(lines, size).save(out / f"{key}.pdf")  # an image-only PDF: no text layer
            qa[key] = questions
    (out / "qa.json").write_text(json.dumps(qa, indent=1) + "\n")
    return qa


def score(out: Path, qa: dict, model_dir: Path, device: str, max_new: int) -> dict:
    from cardinal import read
    from pipeline.synth_values import normalize_exact

    model = read.load_model(model_dir, device)
    if model is None:
        raise SystemExit(f"no model in {model_dir}")
    rows, start = [], time.time()
    for key, questions in qa.items():
        pages = read.load_pages(out / f"{key}.pdf", None)
        for question, reference in questions:
            answer, _, _ = read.read_document(model, pages, question, 1024, max_new)
            answer = answer.strip()
            rows.append(
                {
                    "page": key,
                    "question": question,
                    "reference": reference,
                    "answer": answer,
                    "contains": reference.lower() in answer.lower(),
                    "exact": normalize_exact(answer) == normalize_exact(reference),
                }
            )
    result = {
        "model": str(model_dir),
        "questions": len(rows),
        "contains": sum(r["contains"] for r in rows),
        "exact": sum(r["exact"] for r in rows),
        "seconds": round(time.time() - start, 1),
        "rows": rows,
    }
    (out / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render and score the 12 out-of-distribution scans."
    )
    parser.add_argument("--out", type=Path, required=True, help="folder for the PDFs and results")
    parser.add_argument("--model", type=Path, help="model folder (checkpoint.pt + tokenizer)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new", type=int, default=30)
    args = parser.parse_args()
    qa = render(args.out)
    print(f"{len(qa)} pages in {args.out}")
    if args.model:
        result = score(args.out, qa, args.model, args.device, args.max_new)
        for r in result["rows"]:
            mark = "ok " if r["exact"] else ("~  " if r["contains"] else "no ")
            print(
                f"{mark}{r['page']:12s} {r['question'][:32]:32s} {r['reference']:20s} {r['answer'][:40]!r}"
            )
        print(
            f"exact {result['exact']}/{result['questions']}, "
            f"contains {result['contains']}/{result['questions']}"
        )


if __name__ == "__main__":
    main()

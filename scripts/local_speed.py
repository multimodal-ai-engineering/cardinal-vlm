"""Local speed: load time, peak memory and seconds per item on this laptop, for
our Track B model and a SmolVLM model. Synthetic inputs only.

Inputs, both drawn here; the script takes no image paths:
- reading: the "receipt" page of scripts/ood_scans.py (850 x 1100, 28 px
  text), question "What is the total?", at most 32 new tokens;
- captioning: a drawn outdoor scene (sky, hill, house, tree, sun; 640 x 480),
  the caption prompt, at most 30 new tokens.
Each model gets the prompts and decoding of the eval harness:
eval/track_b_eval.py for ours, eval/external_eval.py for SmolVLM (its chat
template, short-answer instruction, image processor). Greedy, batch size 1,
with a key/value cache on both sides (cardinal/doc_model.py for ours,
transformers generate for SmolVLM). fp32 on MPS and CPU for both.

Setup, separate and the only network use: the pinned SmolVLM snapshot into a
scratch folder, by either command:

    uv run python -m eval.external_eval --fetch smolvlm-256m --local-dir ~/scratch/smolvlm-256m
    uv run hf download HuggingFaceTB/SmolVLM-256M-Instruct \\
        --revision d039ab0d4b9311b617e8ffec1d06c8464364aeb3 \\
        --include "*.json" --include merges.txt --include model.safetensors \\
        --local-dir ~/scratch/smolvlm-256m

(500M: smolvlm-500m, HuggingFaceTB/SmolVLM-500M-Instruct at
753c1752602b5e739af7a7fa6947a635051897a3.) Our model folder is the one
`cardinal read` uses: checkpoint.pt plus the tokenizer files.

Measure, offline:

    uv run python scripts/local_speed.py --cardinal <track-b folder> \\
        --smolvlm ~/scratch/smolvlm-256m --smolvlm-name smolvlm-256m

Each model runs in its own child process, so its peak memory is its own.
The child loads and measures under cardinal.offline.no_network(): opening an
internet socket raises, and the Hugging Face offline flags are set.

Reported per model: load_seconds (weights to device, ready), seconds per
item for each input (mean of --repeats runs after one warm-up), the answers,
peak_rss_mib (the process's maximum resident set) and, on MPS,
peak_mps_driver_mib (Metal driver allocations, sampled after each item).
Results go to runs/local_speed/<timestamp>.json with the commit.
"""

import argparse
import io
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # repo root, for `cardinal`, `eval`, `scripts`

READ_QUESTION = "What is the total?"


# ---------------------------------------------------------------------------
# 1. Synthetic inputs
# ---------------------------------------------------------------------------


def reading_page() -> Image.Image:
    from scripts import ood_scans

    lines, _ = ood_scans.PAGES["receipt"]
    return ood_scans.page_image(lines, 28)


def outdoor_scene() -> Image.Image:
    """A drawn photo-like scene: sky, hill, house, tree, sun. No camera image."""
    image = Image.new("RGB", (640, 480), (140, 190, 235))
    pen = ImageDraw.Draw(image)
    pen.ellipse((-200, 300, 840, 760), fill=(90, 160, 70))  # hill
    pen.ellipse((500, 40, 580, 120), fill=(250, 220, 80))  # sun
    pen.rectangle((200, 250, 340, 360), fill=(200, 80, 60))  # house
    pen.polygon([(185, 250), (270, 180), (355, 250)], fill=(110, 60, 40))  # roof
    pen.rectangle((255, 300, 285, 360), fill=(80, 50, 30))  # door
    pen.rectangle((430, 260, 450, 360), fill=(100, 70, 40))  # trunk
    pen.ellipse((390, 180, 490, 290), fill=(40, 120, 50))  # crown
    return image


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# 2. One model per process
# ---------------------------------------------------------------------------


def cardinal_runner(folder: Path, device: torch.device):
    """(answer function per input) for our Track B model."""
    from cardinal import doc_model
    from eval import track_b_eval as ev

    model = doc_model.load(folder, device)

    def answer(image, question, tile, max_new):
        ids, pixels = doc_model.image_inputs(model, image, tile=tile)
        ids = ids + model.encode(f"Question: {question}\nAnswer:")
        return model.tokenizer.decode(doc_model.generate(model, ids, pixels, max_new)).strip()

    return {
        # Documents are tiled and photos are not, as in training and the eval.
        "reading": lambda img: answer(img, READ_QUESTION, True, ev.FIELD_ANSWER_TOKENS),
        "caption": lambda img: answer(img, ev.COCO_PROMPT, False, ev.CAPTION_TOKENS),
    }


def smolvlm_runner(folder: Path, device: torch.device, name: str):
    from eval import external_eval as xe
    from eval import track_b_eval as ev

    ext = xe.load_external(name, device, folder)

    def answer(image, text, max_new):
        return xe.generate(ext, [{"text": text, "image": png_bytes(image)}], max_new)[0]

    read_text = xe.short_answer_text(READ_QUESTION, plain=False)
    return {
        "reading": lambda img: answer(img, read_text, ev.FIELD_ANSWER_TOKENS),
        "caption": lambda img: answer(img, xe.caption_text(plain=False), ev.CAPTION_TOKENS),
    }


def peak_rss_mib() -> float:
    # ru_maxrss is bytes on macOS and KiB on Linux.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / 2**20 if sys.platform == "darwin" else peak / 2**10, 1)


def mps_driver_mib(device: torch.device) -> float | None:
    if device.type != "mps":
        return None
    return round(torch.mps.driver_allocated_memory() / 2**20, 1)


def measure_one(kind: str, folder: Path, device_name: str, repeats: int, name: str) -> dict:
    from cardinal import doc_model
    from cardinal.offline import no_network

    device = doc_model.pick_device(device_name)
    inputs = {"reading": reading_page(), "caption": outdoor_scene()}
    with no_network():
        start = time.time()
        if kind == "cardinal":
            runners = cardinal_runner(folder, device)
        else:
            runners = smolvlm_runner(folder, device, name)
        if device.type == "mps":
            torch.mps.synchronize()
        result = {"model": kind if kind == "cardinal" else name, "folder": str(folder),
                  "device": str(device), "load_seconds": round(time.time() - start, 2)}  # fmt: skip
        mps_peak = mps_driver_mib(device)
        for task, run in runners.items():
            answer = run(inputs[task])  # warm-up: kernels, caches
            times = []
            for _ in range(repeats):
                start = time.time()
                answer = run(inputs[task])
                if device.type == "mps":
                    torch.mps.synchronize()
                times.append(time.time() - start)
                mps_peak = max(filter(None, [mps_peak, mps_driver_mib(device)]), default=None)
            result[task] = {"seconds_per_item": round(sum(times) / len(times), 3),
                            "runs": [round(t, 3) for t in times], "answer": answer}  # fmt: skip
    result["peak_rss_mib"] = peak_rss_mib()
    result["peak_mps_driver_mib"] = mps_peak
    return result


# ---------------------------------------------------------------------------
# 3. Parent: one child per model, then the log
# ---------------------------------------------------------------------------


def run_child(kind: str, folder: Path, args) -> dict:
    command = [sys.executable, __file__, "--one", kind, "--folder", str(folder),
               "--device", args.device, "--repeats", str(args.repeats),
               "--smolvlm-name", args.smolvlm_name]  # fmt: skip
    out = subprocess.run(command, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        print(out.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"{kind} measurement failed")
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Load time, memory and speed on this laptop.")
    parser.add_argument("--cardinal", type=Path, help="Track B folder: checkpoint.pt + tokenizer")
    parser.add_argument("--smolvlm", type=Path, help="SmolVLM snapshot folder (see setup above)")
    parser.add_argument("--smolvlm-name", default="smolvlm-256m",
                        choices=["smolvlm-256m", "smolvlm-500m"])  # fmt: skip
    parser.add_argument("--device", default="auto")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--one", choices=["cardinal", "smolvlm"], help=argparse.SUPPRESS)
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.one:  # child process: measure one model, print one JSON line
        print(json.dumps(measure_one(args.one, args.folder, args.device, args.repeats,
                                     args.smolvlm_name)))  # fmt: skip
        return

    from pipeline.common import git_commit

    results = []
    for kind, folder in (("cardinal", args.cardinal), ("smolvlm", args.smolvlm)):
        if folder:
            results.append(run_child(kind, folder, args))
            print(json.dumps(results[-1]), flush=True)
    if not results:
        raise SystemExit("give --cardinal and/or --smolvlm")
    log = {"commit": git_commit(), "torch": torch.__version__, "platform": sys.platform,
           "repeats": args.repeats, "results": results}  # fmt: skip
    out = REPO / "runs" / "local_speed" / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(log, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

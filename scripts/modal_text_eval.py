"""Run eval/text_only_eval.py (ARC, text only) on Modal, as scripts/modal_train.py runs evals.

The base SmolLM2-360M weights and the Track B checkpoints are on the Volume
`cardinal-data` (scripts/modal_train.py --setup and its training runs). This
script adds the pinned ARC files to the Volume's HF cache once, then scores a
model on one A100. Results come back to the laptop:

- a checkpoint: runs/<run_id>/eval_text_only*.json(l), next to the run's other evals
- the base model: runs/text_only/smollm2-360m-base-<rev>/

    # once: the pinned ARC test files onto the Volume (CPU only, no GPU cost)
    uv run modal run scripts/modal_text_eval.py --setup

    # base SmolLM2-360M, then each Track B checkpoint (no image in the input)
    uv run modal run scripts/modal_text_eval.py --base
    uv run modal run scripts/modal_text_eval.py --eval-run <run id>
    uv run modal run scripts/modal_text_eval.py --eval-run <run id> --limit 50   # smoke

Each GPU call appends one row to COSTS.md (container wall time x the list
prices in COSTS.md), and full evals (no --limit) are appended once to
runs/text_only_evals.jsonl. The billing report stays the authority.

API notes: the same Modal calls as scripts/modal_train.py (modal 1.6.4,
read there 2026-11-27): `gpu="A100-80GB"`, Volume v2 with `volume.commit()`,
`Function.with_options` for resources.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
VOL = "/vol"
RUNS_ROOT = "runs/train"  # Track B runs on the Volume
BASE_OUT = "runs/text_only"  # base-model results on the Volume and on the laptop
CONTAINER_START = time.time()

# List prices, preemptible, from COSTS.md (fetched 2026-11-25); as in modal_train.py.
PRICE_PER_S = {"A100-80GB": 0.000694, "cpu_core": 0.0000131, "memory_gib": 0.00000222}
COMPUTE = {"gpu": "A100-80GB", "cpu": 4, "memory_gib": 16}

app = modal.App("cardinal-text-eval")
volume = modal.Volume.from_name("cardinal-data", version=2)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(requirements=[str(REPO / "scripts" / "modal_requirements.txt")])
    .env({"HF_HOME": f"{VOL}/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONPATH": "/root"})
    .add_local_python_source("pipeline", "track_a", "model", "train", "eval")
)


def local_commit() -> str:
    """HEAD plus `-dirty` when the tree has changes (as in modal_train.py)."""
    try:
        git = ["git", "-C", str(REPO)]
        head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()  # fmt: skip
        dirty = subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True,
                               check=False).stdout.strip()  # fmt: skip
        return head + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "none"


def enter(commit: str) -> None:
    os.chdir("/")  # reload fails while the cwd is inside the Volume
    volume.reload()
    os.chdir(VOL)
    os.environ["CARDINAL_COMMIT"] = commit


def usd_per_hour() -> float:
    """Price of one container hour. Used only for the local ledger, never logged."""
    per_s = (
        PRICE_PER_S[COMPUTE["gpu"]]
        + COMPUTE["cpu"] * PRICE_PER_S["cpu_core"]
        + COMPUTE["memory_gib"] * PRICE_PER_S["memory_gib"]
    )
    return per_s * 3600


# ---------------------------------------------------------------------------
# Remote functions
# ---------------------------------------------------------------------------


@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=2048, timeout=900)
def setup_data(commit: str) -> list[str]:
    """Download the pinned ARC files into the Volume's HF cache. Setup only."""
    enter(commit)
    subprocess.run([sys.executable, "-m", "eval.text_only_eval", "--fetch"], check=True)
    volume.commit()
    return ["ok"]


@app.function(image=image, volumes={VOL: volume}, gpu=COMPUTE["gpu"], cpu=COMPUTE["cpu"],
              memory=COMPUTE["memory_gib"] * 1024, timeout=3600)  # fmt: skip
def eval_remote(commit: str, run_id: str, limit: int) -> dict[str, bytes]:
    """Score the base model (run_id "") or a Track B run; return the eval files."""
    started = time.time()
    enter(commit)
    command = [sys.executable, "-m", "eval.text_only_eval", "--base-out", BASE_OUT]
    command += ["--run", f"{RUNS_ROOT}/{run_id}"] if run_id else ["--base"]
    if limit:
        command += ["--limit", str(limit)]
    subprocess.run(command, env=os.environ | {"PYTHONUNBUFFERED": "1"}, check=True)
    from eval.text_only_eval import base_out_dir

    out_dir = Path(RUNS_ROOT) / run_id if run_id else base_out_dir(Path(BASE_OUT))
    # The wall time goes into the result itself; a base model has no meta.json to hold it.
    result_path = out_dir / "eval_text_only.json"
    result = json.loads(result_path.read_text())
    result["modal"] = {**COMPUTE, "eval": {"seconds": round(time.time() - CONTAINER_START, 1)},
                       "function_seconds": round(time.time() - started, 1)}  # fmt: skip
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return {p.name: p.read_bytes() for p in sorted(out_dir.glob("eval_text_only*"))}


# ---------------------------------------------------------------------------
# Local side: copy back, log the cost and the result
# ---------------------------------------------------------------------------

EVALS_LOG = REPO / "runs" / "text_only_evals.jsonl"


def save_locally(out: Path, files: dict[str, bytes]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    print(f"copied {len(files)} files to {out}: {', '.join(files)}")
    return json.loads(files["eval_text_only.json"])


def last_running_total(text: str) -> float:
    """The running total of the last spend-log row in COSTS.md (as in modal_train.py)."""
    total = 0.0
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 9 and cells[0].startswith("20") and cells[8].startswith("$"):
            total = float(cells[8].lstrip("$").replace(",", ""))
    return total


def append_cost_row(result: dict) -> None:
    """One COSTS.md row per GPU call, in modal_train.py's table."""
    costs_path = REPO / "COSTS.md"
    text = costs_path.read_text()
    if "## Track B training runs" not in text:
        print("COSTS.md has no Track B table yet; add this row by hand:")
    c, m = result["modal"]["eval"], result["modal"]
    hours, rate = c["seconds"] / 3600, usd_per_hour()
    total = last_running_total(text) + rate * hours
    what = "Text-only eval (ARC)" + (f", {result['limit']} per set" if result["limit"] else "")
    gpu = f"{m['gpu']} + {m['cpu']} cores + {m['memory_gib']} GiB"
    row = (
        f"| {time.strftime('%Y-%m-%d')} | {result['run_id']} eval_text_only | {what} | {gpu} | "
        f"{hours:.3f} | ${rate:.2f} | ${rate * hours:.2f} | - | "
        f"${total:.2f} |"
    )
    if "## Track B training runs" in text:
        costs_path.write_text(text.rstrip("\n") + "\n" + row + "\n")
    print(row)


def log_eval(result: dict) -> None:
    """Append a full eval to runs/text_only_evals.jsonl, once per (run, task, step)."""
    if result.get("limit"):
        return
    key = (result["run_id"], result["task"], result["checkpoint_step"])
    if EVALS_LOG.exists():
        for line in EVALS_LOG.read_text().splitlines():
            r = json.loads(line)
            if (r["run_id"], r["task"], r["checkpoint_step"]) == key:
                return
    with open(EVALS_LOG, "a") as f:
        f.write(json.dumps(result) + "\n")
    print(f"{EVALS_LOG.name}: {key}")


@app.local_entrypoint()
def main(setup: bool = False, base: bool = False, eval_run: str = "", limit: int = 0):
    commit = local_commit()
    if setup:
        setup_data.remote(commit)
        print("ARC files are on the Volume")
        return
    assert base != bool(eval_run), "give exactly one of --base or --eval-run <run id>"
    files = eval_remote.remote(commit, eval_run, limit)
    result = json.loads(files["eval_text_only.json"])
    out = (
        REPO / "runs" / eval_run
        if eval_run
        else (REPO / BASE_OUT / result["run_id"].replace("@", "-"))
    )
    save_locally(out, files)
    append_cost_row(result)
    log_eval(result)

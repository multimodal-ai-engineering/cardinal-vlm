"""Train Track B on Modal: `train.train` on one GPU, data and checkpoints on the Volume.

The packed tables (written by scripts/modal_pipeline.py) and the pinned
Hugging Face weights live on the Volume `cardinal-data`. The training run
writes to /vol/runs/train/<run_id>/ on the Volume. When it ends, this script
copies the run's small files (config.yaml, meta.json, metrics.jsonl, eval_*)
to runs/<run_id>/ on the laptop. Checkpoints (*.pt) stay on the Volume.

    # once: pinned SmolLM2-360M weights onto the Volume (SigLIP2 is there already)
    uv run modal run scripts/modal_train.py --setup

    # smoke run, then the full run; --detach keeps the run alive if the laptop disconnects
    uv run modal run --detach scripts/modal_train.py --config configs/track_b_stage1.yaml --steps 30
    uv run modal run --detach scripts/modal_train.py --config configs/track_b_stage2.yaml \
        --init-from <stage-1 run id>
    uv run modal run --detach scripts/modal_train.py --config configs/track_b_stage3.yaml \
        --init-from <stage-2 run id>

    # after a disconnect: copy the run back and log its cost
    uv run modal run scripts/modal_train.py --fetch <run id>

    # eval (eval/track_b_eval.py) on the same GPU type: one task, or all seven
    uv run modal run --detach scripts/modal_train.py --eval-run <run id> --task all
    uv run modal run scripts/modal_train.py --eval-run <run id> --task cv_bench --limit 50

    # external baselines (eval/external_eval.py): pinned SmolVLM weights onto the
    # Volume once (CPU only), then a smoke check and the full run per model
    uv run modal run scripts/modal_train.py --setup-external
    uv run modal run scripts/modal_train.py --eval-external smolvlm-256m --task all --limit 50
    uv run modal run --detach scripts/modal_train.py --eval-external smolvlm-256m --task all
    uv run modal run --detach scripts/modal_train.py --eval-external smolvlm-500m --task all
    # after --detach: copy back, log the cost and the evals
    uv run modal run scripts/modal_train.py --fetch-external ext_smolvlm-256m --task all

    # Unit 10: stage-1 vs stage-2 captions on 12 COCO val images (eval/stage_compare.py)
    uv run modal run scripts/modal_train.py --compare <stage-1 run id>,<stage-2 run id>

Full evals (no --limit) are also appended to runs/track_b_evals.jsonl.
External runs live on the Volume under runs/external/<run_id> (run id
ext_<model>, or ext_<model>-plain with --plain-prompts) and come back to
runs/<run_id>/ like any other run. They use 16 cores and 64 GiB next to the
A100: SmolVLM's image preprocessing (2048 px resize, 512 px crops) runs on
the CPU at ~0.2 s per image and would otherwise leave the GPU waiting.
Estimate (2026-12-03, from FLOPs, not yet measured): ~53k image forwards of
13-17 views at 512 px, 45-90 min per model for `--task all`
on an A100 + 16 cores + 64 GiB; the 500M model sits at the upper end.
The --limit 50 smoke run's per-task `seconds` give a better figure:
scale each by the task's item count / 50.

Cost. Each run's meta.json gets a `modal` block: GPU, cores, memory, the
container's wall time and the cost at the list prices in COSTS.md
(GPU + CPU cores + memory GiB, per second). `--fetch` and a finished run
append one row to COSTS.md. The billing report stays the authority; it also
counts image builds and any preempted attempt, which this script cannot see.

API notes (modal 1.6.4; modal.com/docs, read 2026-11-27):
- `gpu="A100-80GB"` requests an 80 GB A100 (guide/gpu).
- `timeout` is per attempt, 1 s to 24 h (guide/timeouts). Each retry gets a
  new timeout.
- GPU Functions are always preemptible; `nonpreemptible` does not apply to
  them. On preemption Modal restarts the Function on the same input
  (guide/preemption). The same input carries the same run id, and train.py
  resumes from the run's resume.pt, so a restart loses at most
  `train.checkpoint_every` steps. No `retries`: a code error should stop the
  run, not repeat it at GPU prices.
- `modal run --detach` keeps the app running after the local client exits
  (guide/apps). The local entrypoint then never sees the result, hence --fetch.
- `Function.with_options(gpu=, cpu=, memory=, timeout=)` sets resources per
  call (reference/modal.Function), so they come from the config's `compute`.
- Volumes (guide/volumes): v2; writes become visible to other containers
  after `volume.commit()` (also run in the background and at exit).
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
CONFIGS = "/root/configs"
RUNS_ROOT = "runs/train"  # on the Volume
EXTERNAL_ROOT = "runs/external"  # external baselines, on the Volume
EXTERNAL_COMPUTE = {"gpu": "A100-80GB", "cpu": 16, "memory_gib": 64}
CONTAINER_START = time.time()  # module import time in the container: close to its start

# List prices, preemptible, from COSTS.md (fetched 2026-11-25).
PRICE_PER_S = {
    "A100-80GB": 0.000694,
    "L4": 0.000222,
    "cpu_core": 0.0000131,
    "memory_gib": 0.00000222,
}

app = modal.App("cardinal-train")
volume = modal.Volume.from_name("cardinal-data", version=2)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(requirements=[str(REPO / "scripts" / "modal_requirements.txt")])
    # Eval only: CIDEr's PTB tokenizer runs a Java jar. Same pins as the
    # `eval` dependency group in pyproject.toml / uv.lock.
    .apt_install("default-jre-headless")
    .uv_pip_install("pycocoevalcap==1.2", "pycocotools==2.0.11")
    .env(
        {
            "HF_HOME": f"{VOL}/hf",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            # The packages below are copied to /root; the training subprocess runs
            # from the Volume root, so it needs /root on its path.
            "PYTHONPATH": "/root",
        }
    )
    .add_local_python_source("pipeline", "track_a", "model", "train", "eval")
    .add_local_dir(REPO / "configs", CONFIGS)
)


def local_commit() -> str:
    """HEAD plus `-dirty` when the tree has changes (as in modal_pipeline.py)."""
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "none"


def enter(commit: str) -> None:
    os.chdir("/")  # reload fails while the cwd is inside the Volume
    volume.reload()
    os.chdir(VOL)
    os.environ["CARDINAL_COMMIT"] = commit


def run_files(run_dir: Path) -> dict[str, bytes]:
    """Every file of a run except checkpoints, keyed by name."""
    return {
        p.name: p.read_bytes()
        for p in sorted(run_dir.iterdir())
        if p.is_file() and p.suffix != ".pt"
    }


def usd_per_hour(gpu: str, cpu_cores: float, memory_gib: float) -> float:
    """Price of one container hour. Used only for the local ledger, never logged."""
    per_s = (
        PRICE_PER_S[gpu]
        + cpu_cores * PRICE_PER_S["cpu_core"]
        + memory_gib * PRICE_PER_S["memory_gib"]
    )
    return per_s * 3600


def record_cost(run_dir: Path, compute: dict, job: str, started: float) -> dict:
    """Add this container's compute and wall time to meta.json under `modal`."""
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    block = {"gpu": compute["gpu"], "cpu_cores": compute["cpu"],
             "memory_gib": compute["memory_gib"]}  # fmt: skip
    block[job] = {"seconds": round(time.time() - CONTAINER_START, 1)}
    block[job]["function_seconds"] = round(time.time() - started, 1)
    meta["modal"] = meta.get("modal", {}) | block
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


# ---------------------------------------------------------------------------
# Remote functions
# ---------------------------------------------------------------------------


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=8192, timeout=1800)
def setup_weights(commit: str) -> dict:
    """Download the pinned SmolLM2-360M weights (and SigLIP2, if missing) to the Volume.
    Setup only: training loads them with local_files_only."""
    from huggingface_hub import snapshot_download

    from model.loaders import SIGLIP2_512_WEIGHTS, SIGLIP2_WEIGHTS, SMOLLM2_360M_WEIGHTS

    enter(commit)
    out = {}
    # SIGLIP2_512_WEIGHTS: the v0.3 encoder (configs/track_b_v03_stage1.yaml).
    for spec in (SIGLIP2_WEIGHTS, SIGLIP2_512_WEIGHTS, SMOLLM2_360M_WEIGHTS):
        path = snapshot_download(
            spec["repo_id"], revision=spec["revision"], allow_patterns=spec["allow_patterns"]
        )
        out[spec["repo_id"]] = sorted(p.name for p in Path(path).iterdir())
    volume.commit()
    return out


@app.function(image=image, volumes={VOL: volume}, gpu="A100-80GB", cpu=8, memory=32768,
              timeout=8 * 3600)  # fmt: skip
def train_remote(
    commit: str, config_name: str, run_id: str, compute: dict, args: list[str]
) -> dict:
    """Run `python -m train.train` from the Volume root, then record the cost."""
    started = time.time()
    enter(commit)
    command = [sys.executable, "-m", "train.train", "--config", f"{CONFIGS}/{config_name}",
               "--run-id", run_id, "--runs-root", RUNS_ROOT, *args]  # fmt: skip
    print(" ".join(command), flush=True)
    result = subprocess.run(command, env=os.environ | {"PYTHONUNBUFFERED": "1"}, check=False)
    run_dir = Path(RUNS_ROOT) / run_id
    if run_dir.exists() and (run_dir / "meta.json").exists():
        meta = record_cost(run_dir, compute, "train", started)
        meta["modal"]["train"]["exit_code"] = result.returncode
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"train.train exited with {result.returncode}")
    return run_files(run_dir)


@app.function(image=image, volumes={VOL: volume}, gpu="A100-80GB", cpu=8, memory=32768,
              timeout=4 * 3600)  # fmt: skip
def eval_remote(commit: str, run_id: str, task: str, limit: int, compute: dict) -> dict:
    started = time.time()
    enter(commit)
    run_dir = Path(RUNS_ROOT) / run_id
    command = [sys.executable, "-m", "eval.track_b_eval", "--run", str(run_dir), "--task", task,
               "--pipeline-config", f"{CONFIGS}/pipeline_full.yaml"]  # fmt: skip
    if limit:
        command += ["--limit", str(limit)]
    subprocess.run(command, env=os.environ | {"PYTHONUNBUFFERED": "1"}, check=True)
    record_cost(run_dir, compute, f"eval_{task}", started)
    volume.commit()
    return run_files(run_dir)


def external_job(task: str, limit: int) -> str:
    """The meta.json cost key and COSTS.md job. A smoke run gets its own key,
    so the full run that follows under the same run id is still logged."""
    return f"eval_{task}" + (f"_limit{limit}" if limit else "")


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=8192, timeout=1800)
def setup_external_weights(commit: str) -> list[str]:
    """Download the pinned SmolVLM snapshots into the Volume's HF cache. Setup only:
    eval/external_eval.py loads them with local_files_only."""
    from eval.external_eval import EXTERNAL

    enter(commit)
    for name in EXTERNAL:
        subprocess.run([sys.executable, "-m", "eval.external_eval", "--fetch", name], check=True)
    volume.commit()
    return sorted(EXTERNAL)


@app.function(image=image, volumes={VOL: volume}, gpu=EXTERNAL_COMPUTE["gpu"],
              cpu=EXTERNAL_COMPUTE["cpu"], memory=EXTERNAL_COMPUTE["memory_gib"] * 1024,
              timeout=4 * 3600)  # fmt: skip
def external_eval_remote(commit: str, name: str, task: str, limit: int, plain: bool) -> dict:
    """eval/external_eval.py on one model; the cost goes into the run's meta.json."""
    from eval.external_eval import run_id

    started = time.time()
    enter(commit)
    command = [sys.executable, "-m", "eval.external_eval", "--model", name, "--task", task,
               "--pipeline-config", f"{CONFIGS}/pipeline_full.yaml",
               "--runs-root", EXTERNAL_ROOT]  # fmt: skip
    if limit:
        command += ["--limit", str(limit)]
    if plain:
        command += ["--plain-prompts"]
    # The DataLoader workers fork after the tokenizer has run; without this the
    # tokenizers library warns once per worker and turns its threads off anyway.
    env = os.environ | {"PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    subprocess.run(command, env=env, check=True)
    run_dir = Path(EXTERNAL_ROOT) / run_id(name, plain)
    record_cost(run_dir, EXTERNAL_COMPUTE, external_job(task, limit), started)
    volume.commit()
    return run_files(run_dir)


@app.function(image=image, volumes={VOL: volume}, gpu="A100-80GB", cpu=8, memory=32768,
              timeout=3600)  # fmt: skip
def compare_remote(commit: str, stage1_id: str, stage2_id: str, compute: dict) -> dict:
    """eval/stage_compare.py: stage-1 vs stage-2 captions, written to the stage-2 run."""
    started = time.time()
    enter(commit)
    command = [sys.executable, "-m", "eval.stage_compare",
               "--stage1", f"{RUNS_ROOT}/{stage1_id}", "--stage2", f"{RUNS_ROOT}/{stage2_id}",
               "--pipeline-config", f"{CONFIGS}/pipeline_full.yaml"]  # fmt: skip
    subprocess.run(command, env=os.environ | {"PYTHONUNBUFFERED": "1"}, check=True)
    record_cost(Path(RUNS_ROOT) / stage2_id, compute, "stage_compare", started)
    volume.commit()
    return run_files(Path(RUNS_ROOT) / stage2_id)


@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=2048, timeout=600)
def pull_run(run_id: str, root: str = RUNS_ROOT) -> dict:
    enter("none")
    return run_files(Path(root) / run_id)


# ---------------------------------------------------------------------------
# Local side: copy back, log the cost
# ---------------------------------------------------------------------------


def save_locally(run_id: str, files: dict[str, bytes]) -> Path:
    out = REPO / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    print(f"copied {len(files)} files to {out}: {', '.join(files)}")
    return out


COSTS_HEADER = """
## Track B training runs (scripts/modal_train.py)

Rows are appended by `scripts/modal_train.py` from each run's meta.json
(container wall time x list prices above). Preempted attempts and image
builds are not in these rows; check `modal billing report`.

| Date | Run id | What | GPU | Hours | Price/h | Cost | Paid by credits | Running total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
"""


def last_running_total(text: str) -> float:
    """The running total of the last spend-log row in COSTS.md."""
    total = 0.0
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 9 and cells[0].startswith("20") and cells[8].startswith("$"):
            total = float(cells[8].lstrip("$").replace(",", ""))
    return total


def append_cost_row(run_id: str, job: str, what: str) -> None:
    meta = json.loads((REPO / "runs" / run_id / "meta.json").read_text())
    block = meta.get("modal", {})
    if job not in block:
        print(f"no modal.{job} block in meta.json; COSTS.md not changed")
        return
    costs_path = REPO / "COSTS.md"
    text = costs_path.read_text()
    key = f"| {run_id}{'' if job == 'train' else ' ' + job} |"
    if key in text:
        print(f"COSTS.md already lists {run_id} {job}")
        return
    if "## Track B training runs" not in text:
        text = text.rstrip("\n") + "\n" + COSTS_HEADER
    hours = block[job]["seconds"] / 3600
    rate = usd_per_hour(block["gpu"], block["cpu_cores"], block["memory_gib"])
    total = last_running_total(text) + rate * hours
    gpu = f"{block['gpu']} + {block['cpu_cores']} cores + {block['memory_gib']} GiB"
    row = (
        f"{key} {what} | {gpu} | {hours:.3f} | ${rate:.2f} | "
        f"${rate * hours:.2f} | - | ${total:.2f} |"
    )
    text = text.rstrip("\n") + "\n" + f"| {time.strftime('%Y-%m-%d')} " + row + "\n"
    costs_path.write_text(text)
    print(f"COSTS.md: {run_id} {job} ${rate * hours:.2f}, running total ${total:.2f}")


EVALS_LOG = REPO / "runs" / "track_b_evals.jsonl"


def log_evals(run_id: str) -> None:
    """Append every full (unlimited) eval_<task>.json of a run to runs/track_b_evals.jsonl,
    once per (run, task, checkpoint step)."""
    seen = set()
    if EVALS_LOG.exists():
        for line in EVALS_LOG.read_text().splitlines():
            r = json.loads(line)
            seen.add((r["run_id"], r["task"], r["checkpoint_step"]))
    for path in sorted((REPO / "runs" / run_id).glob("eval_*.json")):
        result = json.loads(path.read_text())
        if "task" not in result or result.get("limit"):
            continue
        key = (result["run_id"], result["task"], result["checkpoint_step"])
        if key not in seen:
            with open(EVALS_LOG, "a") as f:
                f.write(json.dumps(result) + "\n")
            print(f"{EVALS_LOG.name}: {key}")


def load_local_config(path: str) -> dict:
    import yaml

    return yaml.safe_load((REPO / path).read_text())


def describe(cfg: dict, steps: int) -> str:
    # run_name is track_b_stage<N>; older configs without the suffix were stage 1 or 2.
    name = cfg.get("run_name", "")
    if "stage" in name:
        stage = "stage " + name.rsplit("stage", 1)[1]
    else:
        stage = "stage 1" if cfg["model"]["trainable"]["lm"] is False else "stage 2"
    length = f"{steps} steps (smoke)" if steps else "full"
    return f"Track B {stage}, {cfg['train']['variant']}, seed {cfg['train']['seed']}, {length}"


def run_external(commit: str, name: str, fetch_id: str, task: str, limit: int, plain: bool):
    """Run (or, after --detach, fetch) an external baseline eval, then log it like ours."""
    if name:
        from eval.external_eval import run_id

        ext_id = run_id(name, plain)
        print(f"{ext_id} on {EXTERNAL_COMPUTE['gpu']} (commit {commit}); "
              f"fetch later with --fetch-external {ext_id} --task {task}")  # fmt: skip
        files = external_eval_remote.remote(commit, name, task, limit, plain)
    else:
        ext_id = fetch_id
        files = pull_run.remote(ext_id, EXTERNAL_ROOT)
    save_locally(ext_id, files)
    what = f"External eval {task}" + (f", {limit} items" if limit else "")
    append_cost_row(ext_id, external_job(task, limit), what)
    log_evals(ext_id)


@app.local_entrypoint()
def main(
    config: str = "",
    steps: int = 0,
    init_from: str = "",
    run_id: str = "",
    setup: bool = False,
    fetch: str = "",
    eval_run: str = "",
    task: str = "cv_bench",
    limit: int = 0,
    compare: str = "",
    setup_external: bool = False,
    eval_external: str = "",
    plain_prompts: bool = False,
    fetch_external: str = "",
):
    commit = local_commit()
    if setup:
        print(json.dumps(setup_weights.remote(commit), indent=2))
        return
    if setup_external:
        print("on the Volume:", setup_external_weights.remote(commit))
        return
    if eval_external or fetch_external:
        run_external(commit, eval_external, fetch_external, task, limit, plain_prompts)
        return
    if fetch:
        save_locally(fetch, pull_run.remote(fetch))
        append_cost_row(fetch, "train", "Track B run (fetched)")
        return
    compute = load_local_config("configs/track_b_stage1.yaml")["compute"]
    options = {"gpu": compute["gpu"], "cpu": compute["cpu"],
               "memory": compute["memory_gib"] * 1024}  # fmt: skip
    if eval_run:
        fn = eval_remote.with_options(**options)
        save_locally(eval_run, fn.remote(commit, eval_run, task, limit, compute))
        append_cost_row(
            eval_run, f"eval_{task}", f"Eval {task}" + (f", {limit} items" if limit else "")
        )
        log_evals(eval_run)
        return
    if compare:
        stage1_id, stage2_id = compare.split(",")
        fn = compare_remote.with_options(**options)
        save_locally(stage2_id, fn.remote(commit, stage1_id, stage2_id, compute))
        append_cost_row(stage2_id, "stage_compare", f"Stage 1 vs 2 captions ({stage1_id})")
        return

    assert config, "give --config, --setup, --fetch or --eval-run"
    cfg = load_local_config(config)
    compute = cfg["compute"]
    options = {"gpu": compute["gpu"], "cpu": compute["cpu"], "memory": compute["memory_gib"] * 1024,
               "timeout": int(compute["timeout_hours"] * 3600)}  # fmt: skip
    smoke = f"-smoke{steps}" if steps else ""
    run_id = run_id or (
        f"{cfg['run_name']}-{time.strftime('%Y%m%d-%H%M%S')}{smoke}-s{cfg['train']['seed']}"
    )
    args = ["--steps", str(steps)] if steps else []
    if init_from:
        args += ["--init-from", f"{RUNS_ROOT}/{init_from}/checkpoint.pt"]
    print(f"run {run_id} on {compute['gpu']} (commit {commit}); fetch later with --fetch {run_id}")
    files = train_remote.with_options(**options).remote(
        commit, Path(config).name, run_id, compute, args
    )
    save_locally(run_id, files)
    append_cost_row(run_id, "train", describe(cfg, steps))

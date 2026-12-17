"""Run the data pipeline on Modal, with every byte of image data on the Volume `cardinal-data`.

The laptop has ~19 GB free, so it never holds image data. This app runs the
same stage functions as `make pipeline` (pipeline/*.py) inside Modal
containers, with the Volume mounted at /vol as the working directory, so
config paths such as `data/lance/full/images.lance` resolve on the Volume.

Steps, run in this order (`--step`):

| step      | what                                                     | where            |
| --------- | -------------------------------------------------------- | ---------------- |
| setup     | annotation files, Cauldron/CV-Bench/MMBench parquet,      | 1 CPU container  |
|           | pinned SigLIP2 and SmolLM2 tokenizer (pipeline.models)    |                  |
| sample    | configs/pipeline.yaml (2,000 COCO rows + Track A) on Modal | CPU + 1 L4       |
| plan      | catalogs (catalog.py) and the image shard plan            | 1 CPU container  |
| fetch     | download + resize every planned image (fetch.py)          | many CPU, .map   |
| cauldron  | stage-2 Cauldron rows and image shards (cauldron.py)      | CPU, .map        |
| evals     | eval manifests (evalsets.py)                              | 1 CPU container  |
| stage1    | stages 1-7 on configs/pipeline_full.yaml                  | CPU + 1 L4       |
| stage2    | stages 1-7 on configs/pipeline_stage2.yaml                | CPU + 1 L4       |
| keep_previous | tag the current filtered variants `*_global_cos` and copy | 1 CPU container  |
|           | their select/pack stats, before re-running select + pack  |                  |
| clean     | drop untagged Lance versions (`make clean-versions`)      | 1 CPU container  |
| build3b   | fonts, then ~60k synthetic pages (pipeline/synth_pages.py) | CPU, .map        |
| synth3b   | ingest..decontaminate on configs/pipeline_stage3b_synth.yaml | 8 CPU         |
| heldout3b | the 300-page held-out eval set for `--task synth_pages`   | 1 CPU container  |
| merge3b   | synthetic pages + v_stage3_mix replay -> v_stage3b_mix    | 4 CPU            |
| pack3b    | pack v_stage3b_mix (configs/pipeline_stage3b.yaml)        | 8 CPU            |
| collect3b | copy stage-3b stats and driver logs to runs/modal/stage3b | 1 CPU container  |
| *_v03*    | v0.3 high resolution: see the "v0.3" section below         | CPU only         |
| report    | docs/data_report.md, grids, docs/eval_sets.md (local)     | 1 CPU container  |

    uv run modal run scripts/modal_pipeline.py --step setup

API notes (modal 1.6.4; modal.com/docs, read 2026-11-25):
- `modal.Volume.from_name(name, create_if_missing=True, version=2)`: v2
  Volumes have no file-count limit and take concurrent writers to distinct
  files (guide/volumes). Writes are visible to other containers after
  `volume.commit()` (also run in the background and at exit); a container
  sees other containers' commits after `volume.reload()`.
- `@app.function(cpu=..., memory=MiB, gpu="L4", timeout=s)`: cpu is
  physical cores, billed on max(request, usage) (guide/resources). Timeout
  up to 24 h (guide/timeouts). Functions are preemptible by default
  (guide/preemption), so every step is safe to re-run: stages read one tagged
  version and write the next, and fetch skips finished shards.
- `Image.uv_pip_install(requirements=[...])` installs the versions pinned in
  uv.lock (scripts/modal_requirements.txt); `add_local_python_source` ships
  the repo packages at container start (guide/images).

Every remote call gets the local git commit (plus `-dirty` when the tree has
changes), which stage stats record as `commit` (common.git_commit).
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
BUNDLED_FONTS = "/root/cardinal_fonts"

app = modal.App("cardinal-pipeline")
volume = modal.Volume.from_name("cardinal-data", create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(requirements=[str(REPO / "scripts" / "modal_requirements.txt")])
    .env({"HF_HOME": f"{VOL}/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_python_source("pipeline", "track_a", "model")  # model.tiling and model.pins
    .add_local_dir(REPO / "configs", CONFIGS)
    .add_local_dir(REPO / "cardinal" / "data" / "fonts", BUNDLED_FONTS)  # DejaVu, for build3b
)

STAGES = ["ingest", "validate", "dedup", "decontaminate", "score", "select", "pack"]

# Annotation and metadata files: (URL, path on the Volume, files to unzip or None).
METADATA = [
    (
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        "data/coco/annotations_trainval2017.zip",
        ["annotations/captions_train2017.json", "annotations/captions_val2017.json"],
    ),
    (
        "https://storage.googleapis.com/localized-narratives/annotations/coco_train_captions.jsonl",
        "data/raw/localized_narratives/coco_train_captions.jsonl",
        None,
    ),
    (
        "https://storage.googleapis.com/localized-narratives/annotations/open_images_train_v6_captions.jsonl",
        "data/raw/localized_narratives/open_images_train_v6_captions.jsonl",
        None,
    ),
    (
        "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
        "data/raw/openimages/train-images-boxable-with-rotation.csv",
        None,
    ),
    (
        "https://dl.fbaipublicfiles.com/textvqa/data/textcaps/TextCaps_0.1_train.json",
        "data/raw/textcaps/TextCaps_0.1_train.json",
        None,
    ),
]
for _split in ("Train", "Val"):
    for _kind in ("Questions", "Annotations"):
        METADATA.append(
            (
                f"https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_{_kind}_{_split}_mscoco.zip",
                f"data/raw/vqav2/v2_{_kind}_{_split}_mscoco.zip",
                [],  # unzip every member
            )
        )


def local_commit() -> str:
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
    """Common start of every remote call: run from the Volume root, record the commit."""
    os.chdir("/")  # reload fails while the cwd is inside the Volume
    try:
        volume.reload()  # see commits made by earlier steps
    except (RuntimeError, modal.exception.ConflictError):
        # A reused container can hold an open file on the Volume (hf_xet keeps
        # its log open under HF_HOME). Map tasks do not read each other's
        # writes, so the view from container start is enough for them.
        print("volume reload skipped: open files", flush=True)
    os.chdir(VOL)
    os.environ["CARDINAL_COMMIT"] = commit


def config(name: str) -> dict:
    from pipeline.common import load_config

    return load_config(f"{CONFIGS}/{name}")


# ---------------------------------------------------------------------------
# Setup: metadata, parquet files, model weights
# ---------------------------------------------------------------------------


def download_to(url: str, dest: str) -> None:
    import urllib.request

    path = Path(dest)
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(1 << 22):
            f.write(chunk)
    tmp.rename(path)


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=4096, timeout=3600)
def setup(commit: str) -> dict:
    import zipfile

    from huggingface_hub import hf_hub_download

    from pipeline import models

    enter(commit)
    full = config("pipeline_full.yaml")
    for url, dest, members in METADATA:
        download_to(url, dest)
        if members is not None:
            with zipfile.ZipFile(dest) as z:
                names = members or z.namelist()
                for name in names:
                    if not (Path(dest).parent / name).exists():
                        z.extract(name, Path(dest).parent)
    ecfg = full["eval_sets"]
    for split in ("test_2d.parquet", "test_3d.parquet"):
        hf_hub_download(
            "nyu-visionx/CV-Bench",
            split,
            repo_type="dataset",
            revision=ecfg["cv_bench_revision"],
            local_dir="data/raw/hf/cv_bench",
        )
    hf_hub_download(
        "lmms-lab-encoder/MMBench",
        "en/dev-00000-of-00001.parquet",
        repo_type="dataset",
        revision=ecfg["mmbench_revision"],
        local_dir="data/raw/hf/mmbench",
    )
    for spec in (models.SIGLIP, models.SMOLLM2_TOKENIZER):
        models.fetch(spec)
    volume.commit()
    files = sorted(
        str(p) for p in Path("data").rglob("*") if p.is_file() and "cache" not in p.parts
    )
    return {"files": len(files), "bytes": sum(Path(f).stat().st_size for f in files)}


# ---------------------------------------------------------------------------
# Plan and fetch images
# ---------------------------------------------------------------------------


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=16384, timeout=3600)
def plan(commit: str) -> dict:
    from pipeline import catalog, fetch

    enter(commit)
    full, stage2 = config("pipeline_full.yaml"), config("pipeline_stage2.yaml")
    ccfg = full["catalog"]
    info = catalog.open_images_info(ccfg["open_images_info"])
    stage1_rows = catalog.stage1_rows(full, info)
    stage2_rows = catalog.stage2_rows(stage2, stage1_rows)
    val_rows = catalog.coco_rows(full, "val")

    shards = fetch.plan_shards(
        catalog.fetch_items(stage1_rows + stage2_rows + val_rows),
        ccfg["shards_dir"],
        ccfg["shard_size"],
    )
    for rows, name in (
        (stage1_rows, "stage1"),
        (stage2_rows, "stage2"),
        (val_rows, "coco_val2017"),
    ):
        catalog.attach_shards(rows, shards)
        catalog.write_catalog(rows, f"{ccfg['dir']}/{name}.parquet")
    Path(ccfg["shards_dir"]).mkdir(parents=True, exist_ok=True)
    Path(f"{ccfg['shards_dir']}/plan.json").write_text(json.dumps(shards))
    volume.commit()
    return {
        "stage1": catalog.counts(stage1_rows),
        "stage2_photo_rows": catalog.counts(stage2_rows),
        "coco_val2017_rows": len(val_rows),
        "shards": len(shards),
        "images": sum(len(s["items"]) for s in shards),
    }


def read_plan(name: str = "plan") -> list[dict]:
    """`plan` (stage 1 and 2 images) or `plan2` (broadened stage 2 and TextVQA val)."""
    ccfg = config("pipeline_full.yaml")["catalog"]
    return json.loads(Path(f"{ccfg['shards_dir']}/{name}.json").read_text())


@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=2048, timeout=600)
def pending_shards(commit: str, plan_name: str = "plan") -> list[int]:
    """Indices of planned shards not written yet."""
    enter(commit)
    return [i for i, s in enumerate(read_plan(plan_name)) if not Path(s["path"]).exists()]


@app.function(
    image=image,
    volumes={VOL: volume},
    cpu=4,
    memory=4096,
    timeout=3600,
    max_containers=40,
    retries=modal.Retries(max_retries=2),
)
def fetch_shard(commit: str, index: int, plan_name: str = "plan") -> dict:
    from pipeline import fetch

    enter(commit)
    ccfg = config("pipeline_full.yaml")["catalog"]
    shard = read_plan(plan_name)[index]
    out = fetch.fetch_shard(
        shard["items"],
        Path(shard["path"]),
        ccfg["max_side"],
        ccfg["jpeg_quality"],
        ccfg["fetch_workers"],
    )
    volume.commit()
    return out


@app.function(
    image=image,
    volumes={VOL: volume},
    cpu=4,
    memory=16384,
    timeout=7200,
    retries=modal.Retries(max_retries=1),
)
def build_cauldron(commit: str, subset: dict) -> dict:
    from huggingface_hub import snapshot_download

    from pipeline import cauldron

    enter(commit)
    cfg = config("pipeline_stage2.yaml")
    local = "data/raw/hf/cauldron"
    snapshot_download(
        "HuggingFaceM4/the_cauldron",
        repo_type="dataset",
        revision=cfg["catalog"]["cauldron_revision"],
        allow_patterns=[f"{subset['name']}/*.parquet"],
        local_dir=local,
    )
    paths = sorted(str(p) for p in Path(local, subset["name"]).glob("*.parquet"))
    stats = cauldron.build(subset, paths, cfg)
    volume.commit()
    return stats


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=16384, timeout=3600)
def build_evals(commit: str) -> dict:
    from pipeline import catalog, evalsets

    enter(commit)
    full = config("pipeline_full.yaml")
    val_rows = catalog.read_catalogs([f"{full['catalog']['dir']}/coco_val2017.parquet"])
    textvqa_path = Path(f"{full['catalog']['dir']}/textvqa_val.parquet")
    textvqa_rows = catalog.read_catalogs([str(textvqa_path)]) if textvqa_path.exists() else None
    summary = evalsets.build(full, val_rows, textvqa_rows)
    volume.commit()
    return summary


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def run_one(config_name: str, stage: str) -> dict:
    import importlib

    cfg = config(config_name)
    module = importlib.import_module(f"pipeline.{stage}")
    start = time.time()
    stats = module.run(cfg)
    volume.commit()
    keep = ("rows_in", "rows_out", "removed_by_reason", "variants", "seconds")
    return {"stage": stage, "wall_seconds": round(time.time() - start, 1)} | {
        k: stats[k] for k in keep if k in stats
    }


@app.function(
    image=image,
    volumes={VOL: volume},
    cpu=8,
    memory=49152,
    timeout=6 * 3600,
    retries=modal.Retries(max_retries=1),
)
def run_stage(commit: str, config_name: str, stage: str) -> dict:
    enter(commit)
    return run_one(config_name, stage)


# Score is the only stage that can use a GPU. Modal accepts a GPU function only
# once the workspace has a payment method, so the GPU is chosen at launch:
# CARDINAL_SCORE_GPU=L4 (default) or CARDINAL_SCORE_GPU=none, which runs SigLIP
# on 16 CPU cores instead. Score is mostly CPU work (decode, resize,
# preprocessing), so the CPU container costs about the same per image.
SCORE_GPU = os.environ.get("CARDINAL_SCORE_GPU", "L4")
SCORE_RESOURCES = (
    {"gpu": SCORE_GPU, "cpu": 8, "memory": 32768}
    if SCORE_GPU != "none"
    else {"cpu": 16, "memory": 32768}
)


@app.function(
    image=image,
    volumes={VOL: volume},
    timeout=6 * 3600,
    retries=modal.Retries(max_retries=1),
    **SCORE_RESOURCES,
)
def run_score(commit: str, config_name: str) -> dict:
    enter(commit)
    return run_one(config_name, "score")


# ---------------------------------------------------------------------------
# Broadened stage 2 (configs/pipeline_stage2_broad.yaml)
# ---------------------------------------------------------------------------

BROAD = "pipeline_stage2_broad.yaml"

SETUP2 = [
    ("https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_train.json",
     "data/raw/textvqa/TextVQA_0.5.1_train.json"),
    ("https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json",
     "data/raw/textvqa/TextVQA_0.5.1_val.json"),
    ("https://dl.fbaipublicfiles.com/textvqa/data/textocr/TextOCR_0.1_train.json",
     "data/raw/textvqa/TextOCR_0.1_train.json"),
    ("https://www.dropbox.com/s/ix8keeudqrd8hn8/visdial_1.0_train.zip?dl=1",
     "data/raw/visdial/visdial_1.0_train.zip"),
]  # fmt: skip


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=4096, timeout=3600)
def setup2(commit: str) -> dict:
    import zipfile

    from huggingface_hub import hf_hub_download

    enter(commit)
    for url, dest in SETUP2:
        download_to(url, dest)
    with zipfile.ZipFile("data/raw/visdial/visdial_1.0_train.zip") as z:
        if not Path("data/raw/visdial/visdial_1.0_train.json").exists():
            z.extractall("data/raw/visdial")
    ecfg = config("pipeline_full.yaml")["eval_sets"]
    hf_hub_download(
        "HuggingFaceM4/ChartQA", ecfg["chartqa_file"], repo_type="dataset",
        revision=ecfg["chartqa_revision"], local_dir="data/raw/hf/chartqa",
    )  # fmt: skip
    volume.commit()
    return {dest: Path(dest).stat().st_size for _, dest in SETUP2}


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=4096, timeout=3600,
              max_containers=40, retries=modal.Retries(max_retries=2))  # fmt: skip
def lnqa_scan(commit: str, index: int) -> dict:
    """Scan one lnqa parquet file (downloaded to the container's disk, not the Volume)."""
    import tempfile

    from huggingface_hub import hf_hub_download

    from pipeline import lnqa

    enter(commit)
    cfg = config(BROAD)
    lcfg, ccfg = cfg["lnqa"], cfg["catalog"]
    name = f"data/train-{index:05d}-of-{lcfg['files']:05d}.parquet"
    out = f"{ccfg['lnqa_scans']}/{Path(name).stem}.parquet"
    if Path(out).exists():
        return {"file": name, "skipped": True}
    with tempfile.TemporaryDirectory() as tmp:
        path = hf_hub_download(lcfg["repo"], name, repo_type="dataset",
                               revision=lcfg["revision"], local_dir=tmp)  # fmt: skip
        stats = lnqa.scan_file(path, out, ccfg["max_side"], ccfg["jpeg_quality"])
    volume.commit()
    return stats


# Builders are single-threaded (decode, resize, hash per row), so one core each.
@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=8192, timeout=6 * 3600,
              retries=modal.Retries(max_retries=1))  # fmt: skip
def build_source(commit: str, name: str) -> dict:
    """One broadened stage-2 source: download its parquet files (if needed) and build rows."""
    import fnmatch
    import tempfile

    from huggingface_hub import HfApi, hf_hub_download

    from pipeline import stage2_builders

    enter(commit)
    cfg = config(BROAD)
    subset = next(s for s in cfg["sources"] if s["name"] == name)
    if subset.get("local_dir"):
        paths = sorted(str(p) for p in Path(subset["local_dir"]).glob("*.parquet"))
        return stage2_builders.build(subset, paths, cfg)
    files = HfApi().list_repo_files(
        subset["repo"], repo_type="dataset", revision=subset["revision"]
    )
    globs = subset.get("hf_glob") or [f"{subset['hf_dir']}/*.parquet"]
    files = sorted(f for f in files if any(fnmatch.fnmatch(f, g) for g in globs))
    files = files[: subset["files"]] if subset.get("files") else files
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        paths = [
            hf_hub_download(subset["repo"], f, repo_type="dataset",
                            revision=subset["revision"], local_dir=tmp)
            for f in files
        ]  # fmt: skip
        stats = stage2_builders.build(subset, paths, cfg)
    stats["files"] = files
    volume.commit()
    return stats


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=32768, timeout=3600)
def plan2(commit: str) -> dict:
    """Photo rows (COCO, Open Images, TextVQA) with VisDial and matched lnqa turns,
    TextVQA val rows for the eval manifest, and the fetch plan for new images."""
    import pyarrow.parquet as pq

    from pipeline import catalog, fetch, lnqa, stage2_photos

    enter(commit)
    cfg = config(BROAD)
    ccfg = cfg["catalog"]
    info = catalog.open_images_info(ccfg["open_images_info"])
    stage1 = catalog.read_catalogs([f"{ccfg['dir']}/stage1.parquet"])
    vqa = catalog.vqav2_pairs(ccfg["vqav2_train_questions"], ccfg["vqav2_train_annotations"])
    visdial = stage2_photos.visdial_dialogs(ccfg["visdial_train"])

    shard_paths = sorted(str(p) for prefix in ("open_images", "coco_train2017")
                         for p in Path(ccfg["shards_dir"], prefix).glob("*.parquet"))  # fmt: skip
    images = lnqa.pool(shard_paths)
    scans = [r for p in sorted(Path(ccfg["lnqa_scans"]).glob("*.parquet"))
             for r in pq.read_table(p).to_pylist()]  # fmt: skip
    lcfg = cfg["lnqa"]
    lnqa_turns = lnqa.match(scans, images, lcfg["max_distance"], lcfg["max_aspect_diff"])

    photos, photo_counts = stage2_photos.photo_rows(cfg, stage1, vqa, visdial, lnqa_turns)
    textcaps = {r["id"].split("/")[1]: r["text"] for r in stage1 if r["source"] == "textcaps"}
    textvqa, textvqa_deferred, textvqa_counts = stage2_photos.textvqa_rows(cfg, info, textcaps)

    with open(config("pipeline_full.yaml")["eval_sets"]["textvqa_val_json"]) as f:
        val_ids = sorted({q["image_id"] for q in json.load(f)["data"]})
    val_rows = [
        catalog.open_images_row("textvqa_val", i, None, info[i]) for i in val_ids if i in info
    ]

    cached = set()
    for s in read_plan("plan"):
        cached.update(item["key"] for item in s["items"])
    new_items = [it for it in catalog.fetch_items(textvqa + val_rows) if it["key"] not in cached]
    shards = fetch.plan_shards(new_items, f"{ccfg['shards_dir']}/plan2", ccfg["shard_size"])
    old_where = {item["key"]: s["path"] for s in read_plan("plan") for item in s["items"]}
    new_where = {item["key"]: s["path"] for s in shards for item in s["items"]}
    for row in photos + textvqa + val_rows:
        row["image_shard"] = old_where.get(row["image_key"]) or new_where[row["image_key"]]
    catalog.write_catalog(photos, f"{ccfg['build_dir']}/stage2b_photos.parquet")
    catalog.write_catalog(textvqa, f"{ccfg['build_dir']}/textvqa.parquet")
    catalog.write_catalog(textvqa_deferred, f"{ccfg['build_dir']}/deferred/textvqa.parquet")
    catalog.write_catalog(val_rows, f"{ccfg['dir']}/textvqa_val.parquet")
    Path(f"{ccfg['shards_dir']}/plan2.json").write_text(json.dumps(shards))
    volume.commit()
    return {
        "lnqa_scanned": len(scans),
        "lnqa_matched_images": len(lnqa_turns),
        "photo_rows": dict(photo_counts),
        "textvqa": dict(textvqa_counts),
        "textvqa_val_images": len(val_rows),
        "textvqa_val_missing_attribution": len(val_ids) - len(val_rows),
        "new_images_to_fetch": len(new_items),
        "plan2_shards": len(shards),
    }


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=49152, timeout=3600)
def check_new_evals(commit: str, config_name: str, tag: str) -> dict:
    """Read-only: rows of one tagged variant that the current eval manifest would remove
    (for datasets built before TextVQA val and ChartQA test were added). Writes nothing."""

    from pipeline import decontaminate
    from pipeline.lance_io import read_rows

    enter(commit)
    cfg = config(config_name)
    cfg["decontaminate"] |= {
        k: config(BROAD)["decontaminate"][k] for k in ("eval_images_uri", "eval_texts_uri")
    }
    rows, version = read_rows(cfg["dataset_uri"], tag)
    manifest = decontaminate.build_manifest(cfg)
    _, removed, counts = decontaminate.clean_rows(rows, manifest, cfg)
    return {
        "config": config_name, "tag": tag, "version": version, "rows": len(rows),
        "removed_by_reason_and_eval_set": decontaminate.removed_by_eval_set(removed, manifest),
        **counts,
    }  # fmt: skip


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=16384, timeout=1800)
def verify_cauldron_files(commit: str) -> dict:
    """Read-only: do the Cauldron catalogs and shards on the Volume reproduce the images
    ingested by the first stage-2 build (`raw` of configs/pipeline_stage2.yaml)?"""
    from pipeline import catalog, fetch
    from pipeline.lance_io import read_rows

    enter(commit)
    cfg = config("pipeline_stage2.yaml")
    raw, _ = read_rows(cfg["dataset_uri"], "raw")
    out = {}
    for path in cfg["ingest"]["catalogs"]:
        rows = catalog.read_catalogs([path])
        if not rows or not rows[0]["source"].startswith("cauldron_"):
            continue
        source = rows[0]["source"]
        sha = {}
        for shard in sorted({r["image_shard"] for r in rows}):
            sha |= {rec["key"]: rec["sha256"] for rec in fetch.read_shard(shard, with_bytes=False)}
        restored = sorted((r["id"], sha[r["image_key"]]) for r in rows)
        ingested = sorted((r["id"], r["sha256"]) for r in raw if r["source"] == source)
        out[source] = {"rows": len(rows), "identical": restored == ingested}
    return out


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=8192, timeout=1800)
def keep_previous(
    commit: str,
    config_name: str,
    suffix: str,
    tags: tuple = ("v_dedup_filter", "v_dedup_filter_mix"),
    stages: tuple = ("select", "pack"),
) -> dict:
    """Before re-running later stages: tag the current versions `<tag>_<suffix>` (and
    `packed_<tag>_<suffix>` where a packed table exists) so they survive
    clean-versions, and copy the stats of `stages` to `<stage>_<suffix>/`."""
    import shutil

    import lance

    from pipeline.lance_io import set_tag

    enter(commit)
    cfg = config(config_name)
    out = {}
    targets = [(cfg["dataset_uri"], t) for t in tags]
    targets += [(cfg["pack"]["packed_uri"], f"packed_{t}") for t in tags]
    for uri, tag in targets:
        ds = lance.dataset(uri)
        if tag not in ds.tags.list():
            continue  # e.g. stage 2 packs one variant only
        version = ds.tags.list()[tag]["version"]
        set_tag(ds, f"{tag}_{suffix}", version)
        out[f"{uri}:{tag}_{suffix}"] = version
    for stage in stages:
        src = Path(cfg["runs_dir"]) / stage
        shutil.copytree(src, Path(cfg["runs_dir"]) / f"{stage}_{suffix}", dirs_exist_ok=True)
    volume.commit()
    return out


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=8192, timeout=1800)
def clean_versions(commit: str, config_names: list[str]) -> dict:
    """`make clean-versions` on the Volume: drop Lance versions no tag points at."""
    from pipeline.lance_io import drop_untagged_versions

    enter(commit)
    out = {}
    for name in config_names:
        cfg = config(name)
        for uri in (cfg["dataset_uri"], cfg["images_uri"], cfg["pack"]["packed_uri"]):
            before = sum(f.stat().st_size for f in Path(uri).rglob("*") if f.is_file())
            drop_untagged_versions(uri)
            after = sum(f.stat().st_size for f in Path(uri).rglob("*") if f.is_file())
            out[uri] = {"bytes_before": before, "bytes_after": after}
    volume.commit()
    return out


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=8192, timeout=1800)
def merge_clevr_math(commit: str) -> dict:
    """CLEVR-Math turns into the CLEVR rows with the same image (maintainer decision Nov 27)."""
    from pipeline import catalog, stage2_builders

    enter(commit)
    d = config(BROAD)["catalog"]["build_dir"]
    clevr = catalog.read_catalogs([f"{d}/cauldron_clevr.parquet"])
    clevr_math = catalog.read_catalogs([f"{d}/fv_clevr_math.parquet"])
    merged, unmatched, n = stage2_builders.merge_same_images(clevr, clevr_math)
    catalog.write_catalog(merged, f"{d}/cauldron_clevr_merged.parquet")
    catalog.write_catalog(unmatched, f"{d}/fv_clevr_math_unmatched.parquet")
    volume.commit()
    return {"clevr_rows": len(clevr), "clevr_math_rows": len(clevr_math),
            "clevr_math_merged": n, "clevr_math_unmatched": len(unmatched)}  # fmt: skip


@app.function(image=image, volumes={VOL: volume}, cpu=0.25, memory=1024, timeout=12 * 3600)
def drive(commit: str, config_name: str, stages: list[str]) -> list[dict]:
    """Run stages one after another from inside Modal, so the laptop can disconnect.
    Results are appended to runs/modal_driver/<config>.jsonl on the Volume."""
    enter(commit)
    log_path = Path("runs/modal_driver") / f"{Path(config_name).stem}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for stage in stages:
        call = run_score if stage == "score" else run_stage
        args = (commit, config_name) if stage == "score" else (commit, config_name, stage)
        result = call.remote(*args)
        results.append(result)
        with open(log_path, "a") as f:
            f.write(json.dumps(result) + "\n")
        volume.commit()
    return results


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=8192, timeout=1800)
def collect(commit: str, config_names: list[str], grids_root: str) -> dict:
    """Report sections, plus small files to copy back: grids, stats.json, eval summary.

    Grids are written on the Volume at `grids_root/<config>/` and returned
    under the same relative path, so the report's links work in the repo.
    """
    from pipeline import report

    enter(commit)
    out = {"sections": {}, "files": {}, "volume_bytes": {}}
    for name in config_names:
        cfg = config(name)
        grids = Path(grids_root) / Path(name).stem
        out["sections"][name] = report.build(
            cfg, Path("docs/data_report.md"), title=f"## {name}", grids_dir=grids, level="###"
        )
        for f in list(grids.glob("*.png")) + list(Path(cfg["runs_dir"]).rglob("*.json")):
            out["files"][str(f)] = f.read_bytes()
    summary = Path(config("pipeline_full.yaml")["eval_sets"]["dir"]) / "summary.json"
    if summary.exists():
        out["files"][str(summary)] = summary.read_bytes()
    for top in sorted(Path("data").iterdir()):
        out["volume_bytes"][str(top)] = sum(f.stat().st_size for f in top.rglob("*") if f.is_file())
    out["volume_bytes"]["hf"] = sum(f.stat().st_size for f in Path("hf").rglob("*") if f.is_file())
    return out


# ---------------------------------------------------------------------------
# Stage 3: documents, charts and tables at 1344 px (configs/pipeline_stage3_docs.yaml)
# ---------------------------------------------------------------------------

STAGE3 = "pipeline_stage3_docs.yaml"
STAGE3_TAG = "s3_docs_select"


def source_files(subset: dict) -> list[str]:
    """The parquet files of one hub source: glob, then skip `file_offset`, keep `files`."""
    import fnmatch

    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(
        subset["repo"], repo_type="dataset", revision=subset["revision"]
    )
    globs = subset.get("hf_glob") or [f"{subset['hf_dir']}/*.parquet"]
    files = sorted(f for f in files if any(fnmatch.fnmatch(f, g) for g in globs))
    files = files[subset.get("file_offset", 0) :]
    return files[: subset["files"]] if subset.get("files") else files


@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=8192, timeout=6 * 3600,
              retries=modal.Retries(max_retries=1))  # fmt: skip
def build_source3(commit: str, name: str, config_name: str = STAGE3) -> dict:
    """One stage-3 source: read its parquet files and write shards and catalogs
    (672 px for v0.2, the tile budget for configs/pipeline_v03_docs.yaml)."""
    import tempfile

    from huggingface_hub import hf_hub_download

    from pipeline import stage3_builders

    enter(commit)
    cfg = config(config_name)
    subset = next(s for s in cfg["sources"] if s["name"] == name)
    if subset.get("local_dir"):  # Cauldron parquet already on the Volume (step cauldron)
        paths = sorted(str(p) for p in Path(subset["local_dir"]).glob("*.parquet"))
        stats = stage3_builders.build(subset, paths, cfg)
    else:
        files = source_files(subset)
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            paths = [
                hf_hub_download(subset["repo"], f, repo_type="dataset",
                                revision=subset["revision"], local_dir=tmp)
                for f in files
            ]  # fmt: skip
            stats = stage3_builders.build(subset, paths, cfg)
        stats["files"] = files
    volume.commit()
    return stats


@app.function(image=image, volumes={VOL: volume}, cpu=0.25, memory=1024, timeout=12 * 3600)
def drive_build3(
    commit: str, names: list[str], config_name: str = STAGE3, log_name: str = "build3"
) -> list[dict]:
    """Build stage-3 sources in parallel from inside Modal, so the laptop can disconnect.
    Results go to runs/modal_driver/<log_name>.jsonl on the Volume."""
    enter(commit)
    log_path = Path(f"runs/modal_driver/{log_name}.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    n = len(names)
    calls = build_source3.map([commit] * n, names, [config_name] * n, return_exceptions=True)
    for result in calls:
        entry = {"error": str(result)} if isinstance(result, Exception) else result
        results.append(entry)
        with open(log_path, "a") as f:
            f.write(json.dumps({"commit": commit, **entry}, default=str) + "\n")
        volume.commit()
    return results


@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=4096, timeout=1800)
def tag_stage3(commit: str, config_name: str = STAGE3) -> dict:
    """Tag the stage-3 `v_dedup_filter_mix` version `s3_docs_select` (the input to pack)."""
    import lance

    from pipeline.lance_io import set_tag

    enter(commit)
    ds = lance.dataset(config(config_name)["dataset_uri"])
    version = ds.tags.list()["v_dedup_filter_mix"]["version"]
    set_tag(ds, STAGE3_TAG, version)
    volume.commit()
    return {"tag": STAGE3_TAG, "version": version, "rows": lance.dataset(
        ds.uri, version=version).count_rows()}  # fmt: skip


MERGE3 = "pipeline_stage3.yaml"


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=16384, timeout=3600)
def build_text3(commit: str) -> list[dict]:
    """Text-only catalogs (pipeline/text_only.py) and the ARC test files for their
    decontamination, all at pinned revisions."""
    import tempfile

    from huggingface_hub import hf_hub_download

    from pipeline import text_only

    enter(commit)
    cfg = config(MERGE3)
    arc = cfg["arc"]
    for f in arc["files"]:
        hf_hub_download(arc["repo"], f, repo_type="dataset", revision=arc["revision"],
                        local_dir=arc["local_dir"])  # fmt: skip
    out_dir = Path(cfg["merge"]["text_only"][0]).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        for spec in cfg["text_sources"]:
            paths = [
                hf_hub_download(spec["repo"], f, repo_type="dataset",
                                revision=spec["revision"], local_dir=tmp)
                for f in spec["files"]
            ]  # fmt: skip
            results.append(text_only.build(spec, paths, str(out_dir / f"{spec['name']}.parquet")))
            print(json.dumps(results[-1]), flush=True)
    volume.commit()
    return results


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=49152, timeout=4 * 3600,
              retries=modal.Retries(max_retries=1))  # fmt: skip
def merge_stage3(commit: str, config_name: str = MERGE3) -> dict:
    """Documents + stage-2 replay (+ text-only, + extra parts) -> one tagged table."""
    from pipeline import merge3

    enter(commit)
    start = time.time()
    stats = merge3.run(config(config_name), CONFIGS)
    volume.commit()
    keep = ("input", "rows_out", "share", "images_written", "rows_by_source")
    return {"stage": "merge", "wall_seconds": round(time.time() - start, 1)} | {
        k: stats[k] for k in keep
    }


@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=4096, timeout=1800)
def collect_stage3(commit: str) -> dict:
    """Small files to copy back: stage stats, removed.jsonl, grids and the driver logs."""
    enter(commit)
    files = [p for name in (STAGE3, MERGE3) for p in Path(config(name)["runs_dir"]).rglob("*")
             if p.is_file()]  # fmt: skip
    files += [
        p for p in Path("runs/modal_driver").glob("*") if "stage3" in p.name or "build3" in p.name
    ]
    return {str(p): p.read_bytes() for p in files if p.stat().st_size < 50_000_000}


# ---------------------------------------------------------------------------
# Stage 3b: synthetic scanned pages (configs/pipeline_stage3b_synth.yaml)
# ---------------------------------------------------------------------------

SYNTH3B = "pipeline_stage3b_synth.yaml"
MERGE3B = "pipeline_stage3b.yaml"
SYNTH3B_STAGES = ["ingest", "validate", "dedup", "decontaminate"]


@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=2048, timeout=1800)
def fetch_fonts3b(commit: str, config_name: str = SYNTH3B) -> list[dict]:
    """The pinned fonts onto the Volume (data/fonts), sha256 checked."""
    from pipeline import synth_pages

    enter(commit)
    scfg = config(config_name)["synth"]
    out = synth_pages.fetch_fonts(scfg["fonts"], scfg["font_dir"], Path(BUNDLED_FONTS))
    volume.commit()
    return out


@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=4096, timeout=2 * 3600,
              retries=modal.Retries(max_retries=1))  # fmt: skip
def build_synth_chunk(commit: str, chunk: int, config_name: str = SYNTH3B) -> dict:
    """One chunk of synthetic pages: image shards and one catalog part."""
    from pipeline import pack, synth_pages

    enter(commit)
    stats = synth_pages.build_chunk(config(config_name), chunk, pack.load_tokenizer())
    volume.commit()
    return stats


@app.function(image=image, volumes={VOL: volume}, cpu=0.25, memory=2048, timeout=6 * 3600)
def drive_build3b(commit: str, config_name: str = SYNTH3B, log_name: str = "build3b") -> dict:
    """Fonts, every chunk in parallel, then one catalog from the parts.
    Results go to runs/modal_driver/<log_name>.jsonl on the Volume."""
    from pipeline import catalog

    enter(commit)
    cfg = config(config_name)
    log_path = Path(f"runs/modal_driver/{log_name}.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fonts = fetch_fonts3b.remote(commit, config_name)
    n_chunks = -(-cfg["synth"]["pages"] // cfg["synth"]["chunk_pages"])
    results = []
    for result in build_synth_chunk.map([commit] * n_chunks, range(n_chunks),
                                        [config_name] * n_chunks,
                                        return_exceptions=True):  # fmt: skip
        entry = {"error": str(result)} if isinstance(result, Exception) else result
        results.append(entry)
        with open(log_path, "a") as f:
            f.write(json.dumps({"commit": commit, **entry}, default=str) + "\n")
    enter(commit)  # reload: see the chunks' commits
    if any("error" in r for r in results):
        return {"fonts": fonts, "chunks": results, "catalog": None}
    parts = [f"{cfg['catalog']['build_dir']}/parts/{cfg['synth']['source']}_{c:04d}.parquet"
             for c in range(n_chunks)]  # fmt: skip
    rows = catalog.read_catalogs(parts)
    catalog.write_catalog(rows, cfg["ingest"]["catalogs"][0])
    volume.commit()
    summary = {"fonts": len(fonts), "chunks": n_chunks, "rows": len(rows)}
    with open(log_path, "a") as f:
        f.write(json.dumps({"commit": commit, "summary": summary}) + "\n")
    volume.commit()
    return summary | {"chunk_results": results}


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=8192, timeout=3600)
def build_heldout3b(commit: str, config_name: str = SYNTH3B) -> dict:
    """The held-out eval pages, written to synth.heldout.path on the Volume."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from pipeline import pack, synth_pages

    enter(commit)
    start = time.time()
    cfg = config(config_name)
    rows = synth_pages.build_heldout(cfg, pack.load_tokenizer())
    path = Path(cfg["synth"]["heldout"]["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    volume.commit()
    families: dict = {}
    for r in rows:
        families[r["family"]] = families.get(r["family"], 0) + 1
    return {"path": str(path), "pages": len(rows), "questions": sum(len(json.loads(r["qa"]))
            for r in rows), "families": families, "seconds": round(time.time() - start, 1)}  # fmt: skip


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=49152, timeout=4 * 3600,
              retries=modal.Retries(max_retries=1))  # fmt: skip
def merge_stage3b(commit: str, config_name: str = MERGE3B) -> dict:
    """Synthetic pages + a stratified replay sample of a stage-3 table -> one tagged table."""
    from pipeline import merge3b

    enter(commit)
    start = time.time()
    stats = merge3b.run(config(config_name), CONFIGS)
    volume.commit()
    keep = ("input", "rows_out", "share", "images_written", "rows_by_source",
            "synth_turns_dropped_eval_ngram", "synth_rows_dropped_eval_ngram")  # fmt: skip
    return {"stage": "merge", "wall_seconds": round(time.time() - start, 1)} | {
        k: stats[k] for k in keep
    }


@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=4096, timeout=1800)
def collect_stage3b(commit: str) -> dict:
    """Small files to copy back: stage stats, removed lists, grids and the driver log."""
    enter(commit)
    files = [p for name in (SYNTH3B, MERGE3B) for p in Path(config(name)["runs_dir"]).rglob("*")
             if p.is_file()]  # fmt: skip
    files += [p for p in Path("runs/modal_driver").glob("*") if "3b" in p.name]
    return {str(p): p.read_bytes() for p in files if p.stat().st_size < 50_000_000}


# ---------------------------------------------------------------------------
# v0.3 high resolution (configs/track_b_v03_*.yaml). Steps, in run order:
#
#   aspects_v03          rows per aspect-ratio band in the v0.2 doc ingest (read-only)
#   pack_v03_1           stage-1 rows packed for 64 tokens per view
#   pack_v03_2           stage-2 rows packed for 64 tokens per view
#   build_v03_docs       doc sources re-read at the tile budget (one CPU container per source)
#   drive_v03_docs       ingest..select on configs/pipeline_v03_docs.yaml (CARDINAL_SCORE_GPU=none)
#   tag_v03_docs         tag the selected version s3_docs_select
#   build_v03_charts     ~30k synthetic charts (CPU, .map)
#   charts_v03           ingest..decontaminate on configs/pipeline_v03_charts.yaml
#   heldout_v03_charts   300 held-out charts for --task synth_charts
#   merge_v03_3          docs + replay + multiple choice (+ circular) + text-only + charts
#   pack_v03_3           pack v03_stage3_mix
#   build_v03_3b         ~60k synthetic pages at 1536 px (CPU, .map)
#   synth_v03_3b         ingest..decontaminate on configs/pipeline_v03_synth.yaml
#   heldout_v03_3b       the 300 held-out pages at 1536 px for --task synth_pages_hires
#   merge_v03_3b         pages + v03_stage3_mix replay
#   build_v031_3b        v0.3.1: 180k pages at 1536 px (CPU, .map)
#   synth_v031_3b        ingest..decontaminate on configs/pipeline_v031_synth.yaml
#   merge_v031_3b        180k pages + 80k v03_stage3_mix replay
#   pack_v031_3b         pack v031_stage3b_mix
#   merge_v032_3c        v0.3.2: photo text + charts + 40k v031_stage3b_mix replay
#   pack_v032_3c         pack v032_stage3c_mix
#   pack_v03_3b          pack v03_stage3b_mix
#   *_v032_photo_text    v0.3.2 photo text at tiles: see the v0.3.2 section below
#   collect_v03          copy every v0.3 stats file and driver log to runs/modal/v03
#
# v0.3.2 wider synthetic charts (configs/pipeline_v032_charts.yaml):
#   build_v032_charts    ~40k web-style charts (CPU, .map); progress in
#                        runs/modal_driver/build_v032_charts.jsonl
#   charts_v032          ingest..decontaminate on configs/pipeline_v032_charts.yaml
# ---------------------------------------------------------------------------

V03_DOCS = "pipeline_v03_docs.yaml"
V03_CHARTS = "pipeline_v03_charts.yaml"
V03_SYNTH = "pipeline_v03_synth.yaml"
V03_MERGE3 = "pipeline_v03_stage3.yaml"
V03_MERGE3B = "pipeline_v03_stage3b.yaml"
V031_SYNTH = "pipeline_v031_synth.yaml"
V031_MERGE3B = "pipeline_v031_stage3b.yaml"
V032_PHOTO_TEXT = "pipeline_v032_photo_text.yaml"
V032_CHARTS = "pipeline_v032_charts.yaml"
V032_MERGE3C = "pipeline_v032_stage3c.yaml"
V03_CONFIGS = ["pipeline_v03_stage1.yaml", "pipeline_v03_stage2.yaml", V03_DOCS, V03_CHARTS,
               V03_SYNTH, V03_MERGE3, V03_MERGE3B, V032_PHOTO_TEXT, V032_CHARTS]  # fmt: skip


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=8192, timeout=1800)
def aspects(commit: str, config_name: str, tag: str = "raw") -> dict:
    """Rows per aspect-ratio band and source (pipeline/aspect_report.py); writes nothing."""
    from pipeline import aspect_report

    enter(commit)
    return aspect_report.run(config(config_name)["dataset_uri"], tag)


@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=4096, timeout=2 * 3600,
              retries=modal.Retries(max_retries=1))  # fmt: skip
def build_chart_chunk(commit: str, chunk: int, config_name: str = V03_CHARTS) -> dict:
    """One chunk of synthetic charts: image shards and one catalog part. A
    config with `synth.generator: synth_charts_wide` (v0.3.2) draws with
    pipeline/synth_charts_wide.py, else pipeline/synth_charts.py draws."""
    from pipeline import synth_charts, synth_charts_wide

    enter(commit)
    cfg = config(config_name)
    wide = cfg["synth"].get("generator") == "synth_charts_wide"
    stats = synth_charts.build_chunk(cfg, chunk, synth_charts_wide.render_chart if wide else None)
    volume.commit()
    return stats


@app.function(image=image, volumes={VOL: volume}, cpu=0.25, memory=2048, timeout=6 * 3600)
def drive_build_charts(commit: str, config_name: str = V03_CHARTS,
                       log_name: str = "build_v03_charts") -> dict:  # fmt: skip
    """Fonts, every chart chunk in parallel, then one catalog from the parts.
    Results go to runs/modal_driver/<log_name>.jsonl on the Volume."""
    from pipeline import catalog

    enter(commit)
    cfg = config(config_name)
    scfg = cfg["synth"]
    log_path = Path(f"runs/modal_driver/{log_name}.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fonts = fetch_fonts3b.remote(commit, config_name)
    n_chunks = -(-scfg["charts"] // scfg["chunk_charts"])
    results = []
    for result in build_chart_chunk.map([commit] * n_chunks, range(n_chunks),
                                        [config_name] * n_chunks,
                                        return_exceptions=True):  # fmt: skip
        entry = {"error": str(result)} if isinstance(result, Exception) else result
        results.append(entry)
        with open(log_path, "a") as f:
            f.write(json.dumps({"commit": commit, **entry}, default=str) + "\n")
    enter(commit)  # reload: see the chunks' commits
    if any("error" in r for r in results):
        return {"fonts": fonts, "chunks": results, "catalog": None}
    parts = [f"{cfg['catalog']['build_dir']}/parts/{scfg['source']}_{c:04d}.parquet"
             for c in range(n_chunks)]  # fmt: skip
    rows = catalog.read_catalogs(parts)
    catalog.write_catalog(rows, cfg["ingest"]["catalogs"][0])
    volume.commit()
    summary = {"fonts": len(fonts), "chunks": n_chunks, "rows": len(rows)}
    with open(log_path, "a") as f:
        f.write(json.dumps({"commit": commit, "summary": summary}) + "\n")
    volume.commit()
    return summary | {"chunk_results": results}


@app.function(image=image, volumes={VOL: volume}, cpu=2, memory=8192, timeout=3600)
def build_heldout_charts(commit: str) -> dict:
    """The held-out eval charts, written to synth.heldout.path on the Volume."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from pipeline import synth_charts

    enter(commit)
    start = time.time()
    cfg = config(V03_CHARTS)
    rows = synth_charts.build_heldout(cfg)
    path = Path(cfg["synth"]["heldout"]["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    volume.commit()
    families: dict = {}
    for r in rows:
        families[r["family"]] = families.get(r["family"], 0) + 1
    return {"path": str(path), "charts": len(rows), "questions": sum(len(json.loads(r["qa"]))
            for r in rows), "families": families, "seconds": round(time.time() - start, 1)}  # fmt: skip


@app.function(image=image, volumes={VOL: volume}, cpu=1, memory=4096, timeout=1800)
def collect_v03(commit: str) -> dict:
    """Small files to copy back: every v0.3 config's stats and the v0.3 driver logs."""
    enter(commit)
    files = [p for name in V03_CONFIGS for p in Path(config(name)["runs_dir"]).rglob("*")
             if p.is_file()]  # fmt: skip
    files += [p for p in Path("runs/modal_driver").glob("*") if "v03" in p.name]
    return {str(p): p.read_bytes() for p in files if p.stat().st_size < 50_000_000}


# ---------------------------------------------------------------------------
# v0.3.2 photo text at tiles (configs/pipeline_v032_photo_text.yaml). Steps, CPU only:
#
#   plan_v032_photo_text    the plan from annotations, and the question counts
#                           (stage-2 224 px rule vs the tile rule); no images
#   smoke_v032_photo_text   read-only: build 200 planned images and 5 TextVQA val
#                           images in memory; the val images must match the eval
#                           manifest, the others must not. Writes nothing.
#   build_v032_photo_text   plan, then one container per chunk (download, store,
#                           turns), then one catalog from the parts
#   photo_text_v032         ingest, validate, dedup, decontaminate
#   check_v032_photo_text   read-only: zero TextVQA val ImageIDs in the
#                           decontaminated rows; rows, turns and tokens per row
# ---------------------------------------------------------------------------


def photo_text_pack_config(cfg: dict) -> dict:
    """The pack settings the read turn was fitted to, for token counts."""
    fit = cfg["photo_text"]["fit"]
    tiling = fit["tiling"] | {"sources": [cfg["photo_text"]["source"]]}
    return fit | {"tiling": tiling, "conversation_max_turns": 5, "captions_per_image": 1,
                  "caption_prompt": fit["caption_prompts"][0]}  # fmt: skip


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=32768, timeout=3600)
def plan_photo_text(commit: str) -> dict:
    """The plan parquet (one record per image, annotations only) and its counts."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from pipeline import catalog, photo_text

    enter(commit)
    cfg = config(V032_PHOTO_TEXT)
    info = catalog.open_images_info(cfg["photo_text"]["open_images_info"])
    records, counts = photo_text.plan_rows(cfg, info)
    path = Path(photo_text.plan_path(cfg))
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), path)
    volume.commit()
    return dict(counts)


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=8192, timeout=2 * 3600,
              retries=modal.Retries(max_retries=1))  # fmt: skip
def build_photo_text_chunk(commit: str, chunk: int) -> dict:
    """One chunk of the plan: image shard, catalog part, deferred part, eval-side hashes."""
    from pipeline import pack, photo_text

    enter(commit)
    stats = photo_text.build_chunk(config(V032_PHOTO_TEXT), chunk, pack.load_tokenizer())
    volume.commit()
    return stats


@app.function(image=image, volumes={VOL: volume}, cpu=0.25, memory=2048, timeout=6 * 3600)
def drive_build_photo_text(commit: str) -> dict:
    """Plan, every chunk in parallel, then one catalog from the parts.
    Results go to runs/modal_driver/build_v032_photo_text.jsonl on the Volume."""
    from pipeline import catalog, photo_text

    enter(commit)
    cfg = config(V032_PHOTO_TEXT)
    log_path = Path("runs/modal_driver/build_v032_photo_text.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    plan_counts = plan_photo_text.remote(commit)
    with open(log_path, "a") as f:
        f.write(json.dumps({"commit": commit, "plan": plan_counts}) + "\n")
    enter(commit)  # reload: see the plan
    n_chunks = photo_text.chunk_count(cfg)
    results = []
    for result in build_photo_text_chunk.map([commit] * n_chunks, range(n_chunks),
                                             return_exceptions=True):  # fmt: skip
        entry = {"error": str(result)} if isinstance(result, Exception) else result
        results.append(entry)
        with open(log_path, "a") as f:
            f.write(json.dumps({"commit": commit, **entry}, default=str) + "\n")
    enter(commit)  # reload: see the chunks' commits
    if any("error" in r for r in results):
        return {"plan": plan_counts, "chunks": results, "catalog": None}
    name, build_dir = cfg["photo_text"]["source"], cfg["catalog"]["build_dir"]
    rows = catalog.read_catalogs([f"{build_dir}/parts/{name}_{c:04d}.parquet"
                                  for c in range(n_chunks)])  # fmt: skip
    catalog.write_catalog(rows, cfg["ingest"]["catalogs"][0])
    deferred = catalog.read_catalogs([f"{build_dir}/deferred/{name}_{c:04d}.parquet"
                                      for c in range(n_chunks)])  # fmt: skip
    catalog.write_catalog(deferred, f"{build_dir}/deferred/{name}.parquet")
    totals: dict = {}
    for r in results:
        for k, v in r.items():
            if k != "chunk" and isinstance(v, int | float):
                totals[k] = totals.get(k, 0) + v
    summary = {"chunks": n_chunks, "rows": len(rows), "deferred_rows": len(deferred), **totals}
    with open(log_path, "a") as f:
        f.write(json.dumps({"commit": commit, "summary": summary}) + "\n")
    volume.commit()
    return {"plan": plan_counts, "summary": summary}


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=32768, timeout=3600)
def smoke_photo_text(commit: str, n: int = 200, n_val: int = 5) -> dict:
    """Read-only check of the builder and of decontamination on real files.

    Builds `n` planned images (a seeded sample of the plan) and `n_val`
    TextVQA val images in memory, as build_chunk would, and matches each
    against the eval manifest the decontaminate stage builds. Every val image
    must match; no planned image should.
    """
    import random

    import pyarrow.parquet as pq

    from pipeline import catalog, decontaminate, pack, photo_text

    enter(commit)
    cfg = config(V032_PHOTO_TEXT)
    tokenizer = pack.load_tokenizer()
    plan = pq.read_table(photo_text.plan_path(cfg)).to_pylist()
    records = random.Random(0).sample(plan, min(n, len(plan)))
    built = photo_text.build_records(records, cfg, tokenizer)

    val_ids = sorted(photo_text.textvqa_image_ids(cfg["photo_text"]["textvqa_val"]))
    info = catalog.open_images_info(cfg["photo_text"]["open_images_info"])
    val_records = []
    for image_id in random.Random(1).sample(val_ids, n_val):
        row = catalog.open_images_row("textvqa_val", image_id, None, info[image_id])
        val_records.append({"image_id": image_id, "ann_width": None, "ann_height": None,
                            "words": "[]", "questions": "[]",
                            "caption": "A sign with some words on it in a city street.",
                            **{k: row[k] for k in ("license_url", "url", "author", "flickr_id",
                                                    "fetch_url")}})  # fmt: skip
    val_built = photo_text.build_records(val_records, cfg, tokenizer)

    manifest = decontaminate.build_manifest(cfg)

    def matches(out: dict) -> list:
        hits = []
        for row, rec, side in zip(out["rows"], out["shard"], out["eval_side"], strict=True):
            full = row | {k: rec[k] for k in ("sha256", "phash", "orig_sha256")} | side
            hits.append(decontaminate.image_match(full, manifest, cfg))
        return hits

    plan_hits = matches(built)
    val_hits = matches(val_built)
    return {
        "counts": dict(built["counts"]),
        "planned_rows_matching_eval": sum(h is not None for h in plan_hits),
        "val_images_built": len(val_built["rows"]),
        "val_images_matched": [h[0] if h else None for h in val_hits],
        "sizes": sorted({(r["width"], r["height"]) for r in built["shard"]})[:10],
        "examples": [
            {"id": r["id"], "text": r["text"], "qa": json.loads(r["qa"])} for r in built["rows"][:4]
        ],
    }


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=32768, timeout=3600)
def check_photo_text(commit: str) -> dict:
    """Read-only, after decontaminate: TextVQA val ImageIDs left (must be 0),
    rows, turns per group and tokens per row as pack would make them."""
    from collections import Counter

    from pipeline import pack, photo_text
    from pipeline.lance_io import read_rows

    enter(commit)
    cfg = config(V032_PHOTO_TEXT)
    rows, version = read_rows(cfg["dataset_uri"], "decontaminated")
    val_ids = photo_text.textvqa_image_ids(cfg["photo_text"]["textvqa_val"])
    left = photo_text.val_overlap(rows, val_ids)
    pcfg = photo_text_pack_config(cfg)
    tokenizer = pack.load_tokenizer()
    tokens, samples, grids, turns = 0, 0, Counter(), Counter()
    for row in rows:
        grid = pack.grid_for(row, pcfg)
        grids[f"{grid[0]}x{grid[1]}"] += 1
        turns.update(t[2] for t in json.loads(row["qa"]))
        turns["caption"] += row["text"] is not None
        for sample in pack.turns_for(row, pcfg):
            tokens += len(pack.tokenize_sample(sample, tokenizer, pcfg, grid)[0])
            samples += 1
    return {
        "version": version,
        "rows": len(rows),
        "textvqa_val_image_ids_left": len(left),
        "turns": dict(turns),
        "grids": dict(grids),
        "samples": samples,
        "tokens": tokens,
        "tokens_per_row": round(tokens / max(1, len(rows)), 1),
    }


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------


def run_pipeline(commit: str, config_name: str, log: list, stages: list[str]) -> None:
    for stage in stages:
        if stage == "score":
            result = run_score.remote(commit, config_name)  # the only GPU stage
        else:
            result = run_stage.remote(commit, config_name, stage)
        print(json.dumps(result), flush=True)
        log.append(result)


@app.local_entrypoint()
def main(step: str, stages: str = ""):
    """`--stages validate,dedup` runs only those stages of sample/stage1/stage2."""
    commit = local_commit()
    print(f"commit {commit}, step {step}", flush=True)
    start = time.time()
    log: list = []
    if step == "setup":
        log.append(setup.remote(commit))
    elif step == "sample":
        run_pipeline(
            commit, "pipeline.yaml", log, stages.split(",") if stages else STAGES + ["load"]
        )
    elif step == "plan":
        log.append(plan.remote(commit))
    elif step in ("fetch", "fetch2"):
        plan_name = "plan" if step == "fetch" else "plan2"
        todo = pending_shards.remote(commit, plan_name)
        print(f"{len(todo)} shards to fetch", flush=True)
        calls = fetch_shard.map(
            [commit] * len(todo), todo, [plan_name] * len(todo), return_exceptions=True
        )
        for result in calls:
            summary = (
                result
                if isinstance(result, Exception)
                else {k: (len(v) if k == "download_failed" else v) for k, v in result.items()}
            )
            print(str(summary), flush=True)
            log.append(result if not isinstance(result, Exception) else {"error": str(result)})
    elif step == "cauldron":
        subsets = config_local("pipeline_stage2.yaml")["cauldron"]
        for result in build_cauldron.map([commit] * len(subsets), subsets):
            print(json.dumps(result), flush=True)
            log.append(result)
    elif step == "evals":
        log.append(build_evals.remote(commit))
    elif step in ("stage1", "stage2"):
        name = "pipeline_full.yaml" if step == "stage1" else "pipeline_stage2.yaml"
        run_pipeline(commit, name, log, stages.split(",") if stages else STAGES)
    elif step == "setup2":
        log.append(setup2.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "lnqa":
        n = config_local(BROAD)["lnqa"]["files"]
        for result in lnqa_scan.map([commit] * n, range(n), return_exceptions=True):
            print(str(result)[:200], flush=True)
            log.append(result if not isinstance(result, Exception) else {"error": str(result)})
    elif step == "build2":
        names = [s["name"] for s in config_local(BROAD)["sources"]]
        names = [n for n in names if not stages or n in stages.split(",")]
        for result in build_source.map([commit] * len(names), names, return_exceptions=True):
            print(str(result)[:600], flush=True)
            log.append(result if not isinstance(result, Exception) else {"error": str(result)})
    elif step == "plan2":
        log.append(plan2.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "stage2b":
        run_pipeline(commit, BROAD, log, stages.split(",") if stages else STAGES)
    elif step == "merge_clevr_math":
        log.append(merge_clevr_math.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "drive2b":
        # Runs on Modal; follow progress in runs/modal_driver/pipeline_stage2_broad.jsonl.
        call = drive.spawn(commit, BROAD, stages.split(",") if stages else STAGES)
        print(f"spawned driver {call.object_id}", flush=True)
        log.append({"driver_call": call.object_id})
    elif step == "build3":
        # Detach with `modal run --detach`; progress in runs/modal_driver/build3.jsonl.
        names = [s["name"] for s in config_local(STAGE3)["sources"]]
        names = [n for n in names if not stages or n in stages.split(",")]
        call = drive_build3.spawn(commit, names)
        print(f"spawned build3 driver {call.object_id} for {names}", flush=True)
        log.append({"driver_call": call.object_id, "sources": names})
    elif step == "drive3":
        # Stage 3 stops after select; pack belongs to the tiling work.
        # Launch with CARDINAL_SCORE_GPU=none: no row has a caption, so score is CPU work.
        call = drive.spawn(commit, STAGE3, stages.split(",") if stages else STAGES[:-1])
        print(f"spawned driver {call.object_id}", flush=True)
        log.append({"driver_call": call.object_id})
    elif step == "stage3docs":
        # One or more stages of the doc pipeline, waited on (no driver): --stages select
        run_pipeline(commit, STAGE3, log, stages.split(",") if stages else STAGES[:-1])
    elif step == "tag3":
        log.append(tag_stage3.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "text3":
        log.append(build_text3.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "merge3":
        log.append(merge_stage3.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "pack3":
        log.append(run_stage.remote(commit, MERGE3, "pack"))
        print(json.dumps(log[-1], indent=1))
    elif step == "collect3":
        out = collect_stage3.remote(commit)
        dest = REPO / "runs" / "modal" / "stage3"
        for path, data in out.items():
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        print(f"wrote {len(out)} files to {dest}")
    elif step == "build3b":
        # Detach with `modal run --detach`; progress in runs/modal_driver/build3b.jsonl.
        call = drive_build3b.spawn(commit)
        print(f"spawned build3b driver {call.object_id}", flush=True)
        log.append({"driver_call": call.object_id})
    elif step == "synth3b":
        run_pipeline(commit, SYNTH3B, log, stages.split(",") if stages else SYNTH3B_STAGES)
    elif step == "heldout3b":
        log.append(build_heldout3b.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "merge3b":
        log.append(merge_stage3b.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "pack3b":
        log.append(run_stage.remote(commit, MERGE3B, "pack"))
        print(json.dumps(log[-1], indent=1))
    elif step == "collect3b":
        out = collect_stage3b.remote(commit)
        dest = REPO / "runs" / "modal" / "stage3b"
        for path, data in out.items():
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        print(f"wrote {len(out)} files to {dest}")
    elif step == "aspects_v03":
        # Read-only: what lifting validate.max_aspect from 3 to 9 brings back.
        log.append(aspects.remote(commit, STAGE3))
        print(json.dumps(log[-1], indent=1))
    elif step in ("pack_v03_1", "pack_v03_2"):
        name = "pipeline_v03_stage1.yaml" if step == "pack_v03_1" else "pipeline_v03_stage2.yaml"
        log.append(run_stage.remote(commit, name, "pack"))
        print(json.dumps(log[-1], indent=1))
    elif step == "build_v03_docs":
        # Detach with `modal run --detach`; progress in runs/modal_driver/build_v03_docs.jsonl.
        names = [s["name"] for s in config_local(V03_DOCS)["sources"]]
        names = [n for n in names if not stages or n in stages.split(",")]
        call = drive_build3.spawn(commit, names, V03_DOCS, "build_v03_docs")
        print(f"spawned build_v03_docs driver {call.object_id} for {names}", flush=True)
        log.append({"driver_call": call.object_id, "sources": names})
    elif step == "drive_v03_docs":
        # As drive3: stops after select. Launch with CARDINAL_SCORE_GPU=none.
        call = drive.spawn(commit, V03_DOCS, stages.split(",") if stages else STAGES[:-1])
        print(f"spawned driver {call.object_id}", flush=True)
        log.append({"driver_call": call.object_id})
    elif step == "tag_v03_docs":
        log.append(tag_stage3.remote(commit, V03_DOCS))
        print(json.dumps(log[-1], indent=1))
    elif step == "build_v03_charts":
        call = drive_build_charts.spawn(commit)
        print(f"spawned build_v03_charts driver {call.object_id}", flush=True)
        log.append({"driver_call": call.object_id})
    elif step == "charts_v03":
        run_pipeline(commit, V03_CHARTS, log, stages.split(",") if stages else SYNTH3B_STAGES)
    elif step == "build_v032_charts":
        # Detach with `modal run --detach`; progress in runs/modal_driver/build_v032_charts.jsonl.
        call = drive_build_charts.spawn(commit, V032_CHARTS, "build_v032_charts")
        print(f"spawned build_v032_charts driver {call.object_id}", flush=True)
        log.append({"driver_call": call.object_id})
    elif step == "charts_v032":
        run_pipeline(commit, V032_CHARTS, log, stages.split(",") if stages else SYNTH3B_STAGES)
    elif step == "heldout_v03_charts":
        log.append(build_heldout_charts.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "merge_v03_3":
        log.append(merge_stage3.remote(commit, V03_MERGE3))
        print(json.dumps(log[-1], indent=1, default=str))
    elif step == "pack_v03_3":
        log.append(run_stage.remote(commit, V03_MERGE3, "pack"))
        print(json.dumps(log[-1], indent=1))
    elif step == "build_v03_3b":
        call = drive_build3b.spawn(commit, V03_SYNTH, "build_v03_3b")
        print(f"spawned build_v03_3b driver {call.object_id}", flush=True)
        log.append({"driver_call": call.object_id})
    elif step == "synth_v03_3b":
        run_pipeline(commit, V03_SYNTH, log, stages.split(",") if stages else SYNTH3B_STAGES)
    elif step == "heldout_v03_3b":
        log.append(build_heldout3b.remote(commit, V03_SYNTH))
        print(json.dumps(log[-1], indent=1))
    elif step == "merge_v03_3b":
        log.append(merge_stage3b.remote(commit, V03_MERGE3B))
        print(json.dumps(log[-1], indent=1))
    elif step == "pack_v03_3b":
        log.append(run_stage.remote(commit, V03_MERGE3B, "pack"))
        print(json.dumps(log[-1], indent=1))
    elif step == "build_v031_3b":
        call = drive_build3b.spawn(commit, V031_SYNTH, "build_v031_3b")
        print(f"spawned build_v031_3b driver {call.object_id}", flush=True)
        log.append({"driver_call": call.object_id})
    elif step == "synth_v031_3b":
        run_pipeline(commit, V031_SYNTH, log, stages.split(",") if stages else SYNTH3B_STAGES)
    elif step == "merge_v031_3b":
        log.append(merge_stage3b.remote(commit, V031_MERGE3B))
        print(json.dumps(log[-1], indent=1))
    elif step == "pack_v031_3b":
        log.append(run_stage.remote(commit, V031_MERGE3B, "pack"))
        print(json.dumps(log[-1], indent=1))
    elif step == "merge_v032_3c":
        log.append(merge_stage3b.remote(commit, V032_MERGE3C))
        print(json.dumps(log[-1], indent=1))
    elif step == "pack_v032_3c":
        log.append(run_stage.remote(commit, V032_MERGE3C, "pack"))
        print(json.dumps(log[-1], indent=1))
    elif step == "plan_v032_photo_text":
        log.append(plan_photo_text.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "smoke_v032_photo_text":
        log.append(smoke_photo_text.remote(commit))
        print(json.dumps(log[-1], indent=1, default=str))
    elif step == "build_v032_photo_text":
        # Detach with `modal run --detach`; progress in
        # runs/modal_driver/build_v032_photo_text.jsonl.
        call = drive_build_photo_text.spawn(commit)
        print(f"spawned build_v032_photo_text driver {call.object_id}", flush=True)
        log.append({"driver_call": call.object_id})
    elif step == "photo_text_v032":
        stages_run = stages.split(",") if stages else SYNTH3B_STAGES
        run_pipeline(commit, V032_PHOTO_TEXT, log, stages_run)
    elif step == "check_v032_photo_text":
        log.append(check_photo_text.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "collect_v03":
        out = collect_v03.remote(commit)
        dest = REPO / "runs" / "modal" / "v03"
        for path, data in out.items():
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        print(f"wrote {len(out)} files to {dest}")
    elif step == "verify_cauldron":
        log.append(verify_cauldron_files.remote(commit))
        print(json.dumps(log[-1], indent=1))
    elif step == "check_new_evals":
        for name in ("pipeline_full.yaml", "pipeline_stage2.yaml", BROAD):
            log.append(check_new_evals.remote(commit, name, "v_dedup_filter_mix"))
            print(json.dumps(log[-1], indent=1))
    elif step == "keep_previous":
        log.append(keep_previous.remote(commit, "pipeline_full.yaml", "global_cos"))
        print(json.dumps(log[-1], indent=1))
    elif step == "keep_pre_textvqa":
        # Before the rule-4 rerun with TextVQA val and ChartQA test (Nov 27).
        tags = (
            "decontaminated",
            "scored",
            "v_raw",
            "v_dedup",
            "v_dedup_filter",
            "v_dedup_filter_mix",
        )
        stages_kept = ("decontaminate", "score", "select", "pack")
        for name in ("pipeline_full.yaml", "pipeline_stage2.yaml"):
            log.append(keep_previous.remote(commit, name, "pre_textvqa", tags, stages_kept))
            print(json.dumps(log[-1], indent=1))
    elif step == "clean":
        log.append(
            clean_versions.remote(commit, ["pipeline_full.yaml", "pipeline_stage2.yaml", BROAD])
        )
        print(json.dumps(log[-1], indent=1))
    elif step in ("report", "report_sample"):
        # Grids for the full run go to docs/data_report/ (committed, small, public
        # licensed images); everything else stays under runs/ (not committed).
        sample = step == "report_sample"
        names = (
            ["pipeline.yaml"] if sample else ["pipeline_full.yaml", "pipeline_stage2.yaml", BROAD]
        )
        grids_root = "runs/modal/sample_grids" if sample else "docs/data_report"
        out = collect.remote(commit, names, grids_root)
        dest = REPO / "runs" / "modal" / step
        for path, data in out["files"].items():
            target = REPO / path if path.endswith(".png") else dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        (dest / "sections.json").write_text(json.dumps(out["sections"], indent=2))
        (dest / "volume_bytes.json").write_text(json.dumps(out["volume_bytes"], indent=2))
        summary_key = "data/eval/summary.json"
        if not sample and summary_key in out["files"]:
            from pipeline import evalsets  # local import: the laptop only formats counts

            summary = json.loads(out["files"][summary_key])
            (REPO / "docs" / "eval_sets.md").write_text(evalsets.summary_markdown(summary, commit))
        print(f"wrote {len(out['files'])} files; volume bytes {out['volume_bytes']}")
    else:
        sys.exit(f"unknown step {step}")
    wall = round(time.time() - start, 1)
    logdir = REPO / "runs" / "modal"
    logdir.mkdir(parents=True, exist_ok=True)
    with open(logdir / "steps.jsonl", "a") as f:
        f.write(
            json.dumps(
                {
                    "step": step,
                    "commit": commit,
                    "wall_seconds": wall,
                    "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "log": log,
                },
                default=str,
            )
            + "\n"
        )
    print(f"step {step} done in {wall} s", flush=True)


def config_local(name: str) -> dict:
    import yaml

    with open(REPO / "configs" / name) as f:
        return yaml.safe_load(f)

"""Build Track A training data: pipeline stages 1-8 in order, on one config.

Each stage is the same module `make pipeline` runs. Each reads the tagged
version the previous one wrote and records its stats under `runs_dir`.

    uv run python -m track_a.data --config configs/track_a.yaml
    uv run python -m track_a.data --config configs/track_a.yaml --scenes 2000

Score runs without SigLIP: every row left at that point is a Track A scene,
and score skips SigLIP for those (score.py). The embedder is never loaded.
"""

import argparse
import time

from pipeline import decontaminate, dedup, ingest, load, pack, score, select, validate
from pipeline.common import load_config
from pipeline.lance_io import drop_untagged_versions

STAGES = [
    ("ingest", ingest.run),
    ("validate", validate.run),
    ("dedup", dedup.run),
    ("decontaminate", decontaminate.run),
    ("score", score.run),
    ("select", select.run),
    ("pack", pack.run),
    ("load", load.run),
]


def run(cfg: dict) -> dict:
    stats = {}
    for name, stage in STAGES:
        start = time.time()
        stats[name] = stage(cfg)
        print(
            f"{name:>13}: {stats[name]['rows_in']} -> {stats[name]['rows_out']} rows "
            f"{stats[name]['removed_by_reason'] or ''} ({time.time() - start:.1f} s)"
        )
    # Re-runs overwrite, leaving untagged versions behind; `make clean-versions`
    # does the same for configs/pipeline.yaml.
    for uri in (cfg["dataset_uri"], cfg["images_uri"], cfg["pack"]["packed_uri"]):
        drop_untagged_versions(uri)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Track A data: pipeline stages 1-8.")
    parser.add_argument("--config", default="configs/track_a.yaml")
    parser.add_argument("--scenes", type=int, help="override ingest.track_a_count")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.scenes is not None:
        cfg["ingest"]["track_a_count"] = args.scenes
    run(cfg)


if __name__ == "__main__":
    main()

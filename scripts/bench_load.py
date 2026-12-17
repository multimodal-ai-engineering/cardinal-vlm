"""Loader benchmark: Lance random access vs. an image folder plus a JSONL file.

Both loaders serve the same packed rows of one variant, in the same shuffled
order, through the same collate function, with the same decode and resize.
Only the storage differs:

- lance: `pipeline.load.PackedLanceDataset`, one `take` on the packed rows and
  one `read_blobs` on the images table (keys mapped to row indices) per batch.
- folder: the packed rows exported to `rows.jsonl` (read into memory once,
  as a typical JSONL loader does) and each image written to its own file.

Each loader runs one untimed warm-up epoch (so both read from a warm OS
page cache), then `bench_repeats` timed epochs. We report the mean.

    uv run python scripts/bench_load.py --config configs/pipeline.yaml
"""

import argparse
import json
import platform
import shutil
import statistics
import sys
import time
from pathlib import Path

from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `pipeline`

from pipeline.common import git_commit, load_config, stage_dir
from pipeline.load import decode_resized, lance_dataset, make_loader


class JsonlFolderDataset(Dataset):
    def __init__(self, export_dir: Path, image_size: int):
        self.dir = export_dir
        with open(export_dir / "rows.jsonl") as f:
            self.rows = [json.loads(line) for line in f]
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        return {
            "input_ids": row["input_ids"],
            "loss_mask": row["loss_mask"],
            "sample_starts": row["sample_starts"],
            "image_offsets": row["image_offsets"],
            "images": [
                decode_resized((self.dir / name).read_bytes(), self.image_size)
                for name in row["image_files"]
            ],
        }


def image_suffix(data: bytes) -> str:
    return ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"


def export(lance_ds, out: Path) -> None:
    """Write the packed rows as JSONL and their images as files."""
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    packed = lance_ds.packed.to_table(
        columns=[
            "input_ids",
            "loss_mask",
            "sample_starts",
            "image_offsets",
            "image_sha256",
            "image_ids",
        ]
    ).to_pylist()
    keys = sorted({k for row in packed for k in row["image_sha256"]})
    names = {}
    for key, data in zip(keys, lance_ds.images.get(keys), strict=True):
        names[key] = f"images/{key}{image_suffix(data)}"
        (out / names[key]).write_bytes(data)
    with open(out / "rows.jsonl", "w") as f:
        for row in packed:
            row["image_files"] = [names[k] for k in row.pop("image_sha256")]
            f.write(json.dumps(row) + "\n")


def epoch(dataset: Dataset, batch_size: int, seed: int) -> tuple[float, int, int]:
    rows = images = 0
    start = time.perf_counter()
    for batch in make_loader(dataset, batch_size, seed):
        rows += len(batch["input_ids"])
        images += len(batch["images"])
    return time.perf_counter() - start, rows, images


def bench(dataset: Dataset, batch_size: int, seed: int, repeats: int) -> dict:
    epoch(dataset, batch_size, seed)  # warm-up, not timed
    runs = [epoch(dataset, batch_size, seed + r + 1) for r in range(repeats)]
    seconds = [s for s, _, _ in runs]
    rows, images = runs[0][1], runs[0][2]
    return {
        "epoch_seconds": [round(s, 3) for s in seconds],
        "rows_per_epoch": rows,
        "images_per_epoch": images,
        "samples_per_second_mean": round(statistics.mean(rows / s for s in seconds), 1),
        "images_per_second_mean": round(statistics.mean(images / s for s in seconds), 1),
    }


def run(cfg: dict) -> dict:
    lcfg = cfg["load"]
    lance_ds = lance_dataset(cfg, lcfg["variant"])
    export_dir = Path(lcfg["bench_export_dir"]) / lcfg["variant"]
    export(lance_ds, export_dir)
    folder_ds = JsonlFolderDataset(export_dir, lcfg["image_size"])

    args = (lcfg["batch_size"], cfg["seed"], lcfg["bench_repeats"])
    result = {
        "variant": lcfg["variant"],
        "packed_version": lance_ds.packed.version,
        "commit": git_commit(),
        "seed": cfg["seed"],
        "batch_size": lcfg["batch_size"],
        "num_workers": 0,
        "repeats": lcfg["bench_repeats"],
        "machine": f"{platform.machine()} {platform.system()} {platform.mac_ver()[0]}".strip(),
        "sample": "one packed row (seq_len tokens plus its images)",
        "lance": bench(lance_ds, *args),
        "image_folder_jsonl": bench(folder_ds, *args),
    }
    out = stage_dir(cfg, "load") / "bench.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the Lance loader against files.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    result = run(load_config(parser.parse_args().config))
    for name in ("lance", "image_folder_jsonl"):
        r = result[name]
        print(
            f"{name}: {r['samples_per_second_mean']} samples/s, "
            f"{r['images_per_second_mean']} images/s (epochs {r['epoch_seconds']})"
        )


if __name__ == "__main__":
    main()

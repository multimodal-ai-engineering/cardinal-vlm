"""Stage 8: load.

A PyTorch Dataset over one packed tag. Shuffling happens in the sampler; each
batch then costs one Lance `take` for the token rows and one `read_blobs` on
the images table for the sha256 keys they reference (via `ImageStore`, which
maps each key to a row index once at start-up), so a random order costs no
more than a sequential one.

API notes:
- `LanceDataset.take(indices, columns=...)` returns a pyarrow Table in the
  order of `indices`. Docs: lance.org/guide/read_and_write/#random-read and
  the `take` docstring (pylance 14.0.3).
- `LanceDataset.read_blobs(column, indices=..., preserve_order=True)` returns
  `(row_address, bytes)` pairs in the requested order. Its docstring
  recommends it over `take_blobs` "for training loaders": it plans batched
  reads instead of opening one file handle per blob. Docs: the `read_blobs`
  docstring (pylance 14.0.3) and lance_io.py.
- `torch.utils.data.Dataset.__getitems__(indices)` lets the DataLoader fetch
  a whole batch in one call ("for speedup batched samples loading").
  Docs: docs.pytorch.org/docs/2.15/data.html (torch.utils.data.Dataset);
  torch 2.15 `_MapDatasetFetcher` calls it when automatic batching is on.

Images are decoded and resized to `image_size` squares here, as uint8. Mean
and std normalization belongs to the vision model, so the loader does not
need to know which encoder it feeds.

Stage 3: a packed row may store a tile grid per image (`tile_rows`,
`tile_cols`, written by pack.py). An image with a grid above 1 x 1 becomes
its tiles plus a global view (model/tiling.py), in placeholder order. A row may
also hold no image at all (text-only samples). Packed tags without the grid
columns (stage 1 and 2) read as 1 x 1 everywhere.

Running this module as stage 8 reads one full epoch of `load.variant`,
checks every batch and records throughput.

    uv run python -m pipeline.load --config configs/pipeline.yaml
"""

import argparse
import io
import time

import lance
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, RandomSampler

from model import tiling
from pipeline.common import load_config, write_stats
from pipeline.lance_io import ImageStore

STAGE = "load"

TOKEN_COLUMNS = ["input_ids", "loss_mask", "sample_starts", "image_offsets", "image_sha256"]
GRID_COLUMNS = ["tile_rows", "tile_cols"]


def decode_resized(data: bytes, size: int) -> np.ndarray:
    image = (
        Image.open(io.BytesIO(data)).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    )
    return np.asarray(image, dtype=np.uint8)


def decode_views(data: bytes, grid: tuple[int, int], size: int) -> list[np.ndarray]:
    """The views of one image as (size, size, 3) uint8 arrays, in placeholder order."""
    if grid == (1, 1):
        return [decode_resized(data, size)]  # the stage-2 path, unchanged
    views = tiling.cut_views(Image.open(io.BytesIO(data)), grid, size)
    return [np.asarray(v, dtype=np.uint8) for v in views]


def row_grids(row: dict) -> list[tuple[int, int]]:
    """One (rows, cols) per image; 1 x 1 when the tag has no grid columns."""
    if row.get("tile_rows") is None:
        return [(1, 1)] * len(row["image_sha256"])
    return list(zip(row["tile_rows"], row["tile_cols"], strict=True))


class PackedLanceDataset(Dataset):
    """Packed rows of one variant, with their images, from two Lance datasets."""

    def __init__(self, packed_uri: str, packed_tag: str, images_uri: str, image_size: int):
        self.packed = lance.dataset(packed_uri, version=packed_tag)
        # Every packed row of a tag points at the same version of the images table.
        images_version = self.packed.take([0], columns=["images_version"])["images_version"][0]
        self.images = ImageStore(images_uri, version=images_version.as_py())
        self.image_size = image_size
        has_grid = set(GRID_COLUMNS) <= set(self.packed.schema.names)
        self.columns = TOKEN_COLUMNS + (GRID_COLUMNS if has_grid else [])

    def __len__(self) -> int:
        return self.packed.count_rows()

    def __getitem__(self, index: int) -> dict:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[dict]:
        rows = self.packed.take(indices, columns=self.columns).to_pylist()
        # One image can sit in several samples (captions_per_image > 1, or a
        # conversation split in two); decode and tile it once.
        images = [list(zip(row["image_sha256"], row_grids(row))) for row in rows]
        keys = sorted({k for row_images in images for k, _ in row_images})
        data = dict(zip(keys, self.images.get(keys))) if keys else {}  # text-only batch
        wanted = {key_grid for row_images in images for key_grid in row_images}
        views = {(k, g): decode_views(data[k], g, self.image_size) for k, g in wanted}
        return [
            {
                "input_ids": row["input_ids"],
                "loss_mask": row["loss_mask"],
                "sample_starts": row["sample_starts"],
                "image_offsets": row["image_offsets"],
                "images": [v for key_grid in row_images for v in views[key_grid]],
            }
            for row, row_images in zip(rows, images)
        ]


def collate(samples: list[dict]) -> dict:
    """Stack tokens; concatenate image views. `image_index[k] = (batch row, token
    offset of image k's first placeholder)`. A batch of text-only rows gives
    an empty (0, 3, 0, 0) image tensor.

    `sample_starts` stays a list of lists (rows hold different numbers of
    samples); the trainer turns it into the block-diagonal attention mask
    with `model.lm.packed_mask_and_positions`.
    """
    images = [im for s in samples for im in s["images"]]
    pixels = np.stack(images) if images else np.zeros((0, 0, 0, 3), dtype=np.uint8)
    return {
        "input_ids": torch.tensor([s["input_ids"] for s in samples], dtype=torch.long),
        "loss_mask": torch.tensor([s["loss_mask"] for s in samples], dtype=torch.bool),
        "sample_starts": [s["sample_starts"] for s in samples],
        "images": torch.from_numpy(pixels).permute(0, 3, 1, 2),  # (N views, 3, H, W) uint8
        "image_index": torch.tensor(
            [(b, off) for b, s in enumerate(samples) for off in s["image_offsets"]],
            dtype=torch.long,
        ),
    }


def make_loader(dataset: Dataset, batch_size: int, seed: int, num_workers: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=RandomSampler(dataset, generator=generator),
        collate_fn=collate,
        num_workers=num_workers,
    )


def check_batch(batch: dict, image_tokens: int, image_token_id: int) -> None:
    """Every view has exactly `image_tokens` placeholders, and each image's first
    view sits where its offset says."""
    ids = batch["input_ids"]
    assert int((ids == image_token_id).sum()) == len(batch["images"]) * image_tokens
    for b, off in batch["image_index"].tolist():
        assert bool((ids[b, off : off + image_tokens] == image_token_id).all())
    assert not bool(batch["loss_mask"][ids == image_token_id].any())


def lance_dataset(cfg: dict, variant: str) -> PackedLanceDataset:
    return PackedLanceDataset(
        cfg["pack"]["packed_uri"], f"packed_{variant}", cfg["images_uri"], cfg[STAGE]["image_size"]
    )


def run(cfg: dict) -> dict:
    start = time.time()
    lcfg, pcfg = cfg[STAGE], cfg["pack"]
    dataset = lance_dataset(cfg, lcfg["variant"])
    loader = make_loader(dataset, lcfg["batch_size"], cfg["seed"], lcfg["num_workers"])

    n_rows = n_images = n_batches = 0
    t_epoch = time.time()
    for batch in loader:
        check_batch(batch, pcfg["image_tokens"], pcfg["image_token_id"])
        n_rows += len(batch["input_ids"])
        n_images += len(batch["images"])
        n_batches += 1
    t_epoch = time.time() - t_epoch

    stats = {
        "input_version": dataset.packed.version,
        "input_tag": f"packed_{lcfg['variant']}",
        "output_version": None,  # reads only
        "rows_in": len(dataset),
        "rows_out": n_rows,
        "batches": n_batches,
        "images": n_images,
        "epoch_seconds": round(t_epoch, 3),
        "rows_per_second": round(n_rows / t_epoch, 1) if t_epoch else None,
        "images_per_second": round(n_images / t_epoch, 1) if t_epoch else None,
        "seconds": round(time.time() - start, 2),
    }
    return write_stats(cfg, STAGE, stats, removed=[])


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 8: read one epoch through the loader.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    stats = run(load_config(parser.parse_args().config))
    print(
        f"load {stats['input_tag']}: {stats['rows_out']} rows, {stats['images']} images "
        f"in {stats['epoch_seconds']} s ({stats['rows_per_second']} rows/s)"
    )


if __name__ == "__main__":
    main()

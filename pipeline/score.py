"""Stage 5: score.

Reads `decontaminated`, writes `scored`. Adds one set of columns per row
(see `lance_io.SCORE_FIELDS`) and drops semantic near-duplicates:

1. SigLIP     - image embedding (stored) and cosine(image, caption).
2. caption    - word count, type/token ratio, fraction of stock-phrase trigrams.
3. image      - Laplacian sharpness, brightness, clipped pixels, shortest side.
4. semantic   - `dedup.drop_semantic` on the new embeddings (reason
                `semantic_siglip`). See dedup.py for why it runs here.

Image bytes come from the images table by sha256, one batch at a time, so
memory holds one batch of images rather than the whole dataset.

Nothing is filtered on scores here; stage 6 (select) applies thresholds, so
one scored version serves every threshold setting.

Rows without a caption (stage-2 QA rows) get null SigLIP and caption
columns: there is no caption to compare with the image.

Track A rows get null SigLIP columns. The scenes are flat synthetic shapes,
far outside SigLIP's training photos: their cosines would not rank caption
quality, and their embeddings cluster so tightly that semantic dedup would
merge different scenes (the same failure as pHash, see dedup.py). Their
captions are correct by construction, and sha256 already dedups them.

    uv run python -m pipeline.score --config configs/pipeline.yaml
"""

import argparse
import re
import time

import numpy as np
from PIL import Image

from pipeline import dedup, models
from pipeline.common import STAGE_TAGS, decode_image, load_config, write_stats
from pipeline.lance_io import SCORED_SCHEMA, ImageStore, read_rows, write_rows

STAGE = "score"
INPUT_TAG = STAGE_TAGS["decontaminate"]

# ---------------------------------------------------------------------------
# SigLIP
# ---------------------------------------------------------------------------


class Siglip:
    """SigLIP2 image and text embeddings from the pinned local snapshot.

    API (transformers 5.24.1): `SiglipModel.get_image_features` and
    `get_text_features` return `BaseModelOutputWithPooling`; the embedding is
    `pooler_output`. The checkpoint was trained on lowercased text padded to
    64 tokens, and its Gemma tokenizer does not lowercase, so we do.
    Docs: huggingface.co/docs/transformers/model_doc/siglip2 (Usage tips).
    """

    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoTokenizer, SiglipModel

        path = models.local_path(models.SIGLIP)
        self.device = device or default_device(torch)
        self.model = SiglipModel.from_pretrained(path, local_files_only=True).eval()
        self.model.to(self.device)
        self.image_processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        import torch

        pixels = self.image_processor(images=images, return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            out = self.model.get_image_features(pixel_values=pixels.to(self.device))
        return normalize(out.pooler_output.float().cpu().numpy())

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        import torch

        tokens = self.tokenizer(
            [t.lower() for t in texts],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            out = self.model.get_text_features(input_ids=tokens["input_ids"].to(self.device))
        return normalize(out.pooler_output.float().cpu().numpy())


def default_device(torch) -> str:
    """CUDA on Modal, MPS on the Mac, else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


def siglip_scores(rows: list[dict], embedder, batch_size: int, store: ImageStore) -> None:
    """Fill `embedding` and `siglip_cos` in place, in small batches (8 GB machine)."""
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        datas = store.get([r["sha256"] for r in batch])
        images = [decode_image(data).convert("RGB") for data in datas]
        image_emb = embedder.embed_images(images)
        text_emb = embedder.embed_texts([r["text"] for r in batch])
        cosines = (image_emb * text_emb).sum(axis=1)
        for row, emb, cos in zip(batch, image_emb, cosines, strict=True):
            row["embedding"] = emb.astype(np.float32).tolist()
            row["siglip_cos"] = float(cos)


# ---------------------------------------------------------------------------
# Caption informativeness
# ---------------------------------------------------------------------------


def trigrams(words: list[str]) -> list[tuple[str, ...]]:
    return [tuple(words[i : i + 3]) for i in range(len(words) - 2)]


def stock_trigrams(phrases: list[str]) -> set[tuple[str, ...]]:
    return {t for p in phrases for t in trigrams(re.findall(r"[a-z0-9]+", p.lower()))}


def caption_scores(text: str | None, stock: set[tuple[str, ...]]) -> dict:
    if text is None:
        return {"caption_tokens": None, "caption_ttr": None, "caption_stock_fraction": None}
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    grams = trigrams(words)
    return {
        "caption_tokens": len(words),
        "caption_ttr": len(set(words)) / len(words) if words else 0.0,
        "caption_stock_fraction": sum(g in stock for g in grams) / len(grams) if grams else 0.0,
    }


# ---------------------------------------------------------------------------
# Image quality
# ---------------------------------------------------------------------------


def image_scores(data: bytes, analysis_side: int) -> dict:
    """Sharpness and exposure on a grayscale copy resized to a fixed long side.

    Resizing first makes sharpness comparable across resolutions: the
    Laplacian variance of a 640px photo and a 4000px photo of the same scene
    differ a lot at native size.
    """
    image = decode_image(data)
    width, height = image.size
    gray = image.convert("L")
    scale = analysis_side / max(width, height)
    gray = gray.resize((max(1, round(width * scale)), max(1, round(height * scale))))
    g = np.asarray(gray, dtype=np.float32)
    # 4-neighbour Laplacian on the interior pixels.
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return {
        "sharpness": float(lap.var()) if lap.size else 0.0,
        "brightness": float(g.mean() / 255),
        "clipped_fraction": float(((g <= 5) | (g >= 250)).mean()),
        "min_side": min(width, height),
    }


# ---------------------------------------------------------------------------
# Stage
# ---------------------------------------------------------------------------


def run(cfg: dict, embedder=None) -> dict:
    """`embedder` defaults to the pinned SigLIP2; tests pass a small fake."""
    start = time.time()
    scfg = cfg[STAGE]
    rows, in_version = read_rows(cfg["dataset_uri"], INPUT_TAG)
    images = ImageStore(cfg["images_uri"])

    stock = stock_trigrams(scfg["stock_phrases"])
    for row, data in images.iter_rows(rows):
        row.update(caption_scores(row["text"], stock))
        row.update(image_scores(data, scfg["quality_side"]))
        row["embedding"], row["siglip_cos"] = None, None

    skip = set(scfg["siglip_skip_sources"])
    to_embed = [r for r in rows if r["source"] not in skip and r["text"] is not None]
    t_siglip = time.time()
    if to_embed:
        siglip_scores(to_embed, embedder or Siglip(), scfg["batch_size"], images)
    t_siglip = time.time() - t_siglip

    sem = scfg["semantic_dedup"]
    kept, removed = dedup.drop_semantic(rows, sem["threshold"]) if sem["enabled"] else (rows, [])

    ds = write_rows(kept, cfg["dataset_uri"], STAGE_TAGS[STAGE], schema=SCORED_SCHEMA)
    stats = {
        "input_version": in_version,
        "input_tag": INPUT_TAG,
        "output_version": ds.version,
        "output_tag": STAGE_TAGS[STAGE],
        "rows_in": len(rows),
        "rows_out": len(kept),
        "siglip_rows": len(to_embed),
        "siglip_skipped_rows": len(rows) - len(to_embed),
        "siglip_model": f"{models.SIGLIP['repo_id']}@{models.SIGLIP['revision']}",
        "siglip_seconds": round(t_siglip, 2),
        "score_summary": summarize(kept),
        "images_version": images.version,
        "seconds": round(time.time() - start, 2),
    }
    return write_stats(cfg, STAGE, stats, removed, images)


SUMMARY_COLUMNS = [
    "siglip_cos",
    "caption_tokens",
    "caption_ttr",
    "caption_stock_fraction",
    "sharpness",
    "brightness",
    "clipped_fraction",
    "min_side",
]


def summarize(rows: list[dict]) -> dict:
    """Percentiles per score over non-null values: what select's thresholds cut into."""
    out = {}
    for col in SUMMARY_COLUMNS:
        values = np.array([r[col] for r in rows if r.get(col) is not None], dtype=np.float64)
        if values.size:
            pct = np.percentile(values, [5, 25, 50, 75, 95])
            out[col] = {"n": int(values.size)} | {
                f"p{p}": round(float(v), 4) for p, v in zip((5, 25, 50, 75, 95), pct, strict=True)
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: score rows and drop semantic dups.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    stats = run(load_config(parser.parse_args().config))
    print(
        f"score: {stats['rows_in']} -> {stats['rows_out']} rows {stats['removed_by_reason']} "
        f"(SigLIP on {stats['siglip_rows']} rows, {stats['siglip_seconds']} s)"
    )


if __name__ == "__main__":
    main()

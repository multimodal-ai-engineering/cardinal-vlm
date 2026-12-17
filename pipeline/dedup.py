"""Stage 3: dedup.

Reads `validated`, writes `deduped`. Rows are visited in dataset order and the
first copy is kept.

1. exact_sha256 - identical bytes.
2. near_phash   - pHash Hamming distance <= `phash_max_distance` to a kept row.
3. semantic     - SigLIP image embeddings with cosine above a threshold.
                  `drop_semantic` lives here with the other dedup rules, but
                  stage 5 (score) calls it, right after it computes the
                  embeddings. Running it inside this stage would need the
                  embeddings first, so dedup would have to run twice (once
                  before score, once after) and the stage order would stop
                  being a straight line. Calling it from score keeps
                  "each stage reads the previous tag" true.

Exact and pHash dedup need no pixels: ingest computed sha256 and pHash
from the bytes once and stored them as columns. Only the removed.png grid
reads image bytes, from the images table.

pHash is not applied to Track A scenes. Measured on 2,000 scenes: 837
pairs of different scenes have pHash distance 0, and 3,082 pairs fall
within 4 bits. pHash works on a downsampled grayscale image, so it cannot tell
a red circle from a green one, or the letter E from F. Track A images are
rendered losslessly from a seed, so sha256 already identifies a scene exactly.

    uv run python -m pipeline.dedup --config configs/pipeline.yaml
"""

import argparse
import time

import numpy as np

from pipeline.common import STAGE_TAGS, load_config, removal, write_stats
from pipeline.lance_io import ImageStore, read_rows, write_rows

STAGE = "dedup"
INPUT_TAG = STAGE_TAGS["validate"]


def drop_exact(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    first_by_hash: dict[str, str] = {}
    kept, removed = [], []
    for row in rows:
        first = first_by_hash.setdefault(row["sha256"], row["id"])
        if first == row["id"]:
            kept.append(row)
        else:
            removed.append(removal(row, "exact_sha256", match=first))
    return kept, removed


def chunk_bounds(n_chunks: int, bits: int = 64) -> list[tuple[int, int]]:
    """(shift, width) of `n_chunks` near-equal bit ranges covering a `bits`-bit hash."""
    widths = [bits // n_chunks + (i < bits % n_chunks) for i in range(n_chunks)]
    shifts = [sum(widths[:i]) for i in range(n_chunks)]
    return list(zip(shifts, widths, strict=True))


def drop_near(
    rows: list[dict], max_distance: int, skip_sources: set
) -> tuple[list[dict], list[dict]]:
    """Greedy near-duplicate removal against the pHashes kept so far.

    A full scan compares each hash with every kept hash: O(n^2), about
    3e10 comparisons at 240k rows. Instead, kept hashes are indexed by
    multi-index hashing: the 64 bits are cut into `max_distance + 1` chunks,
    and two hashes within `max_distance` bits must agree exactly on at least
    one chunk (pigeonhole). So the kept hashes that share a chunk with the new
    one are the only candidates. The result equals the full scan: the match
    is the closest kept hash, the earliest one on a tie.
    """
    chunks = chunk_bounds(max_distance + 1)
    buckets: list[dict[int, list[int]]] = [{} for _ in chunks]
    kept_hashes: list[int] = []
    kept_ids: list[str] = []
    kept, removed = [], []
    for row in rows:
        if row["source"] in skip_sources:
            kept.append(row)
            continue
        h = int(row["phash"], 16)
        parts = [(h >> shift) & ((1 << width) - 1) for shift, width in chunks]
        candidates = {p for bucket, part in zip(buckets, parts) for p in bucket.get(part, ())}
        best = min(candidates, key=lambda p: ((kept_hashes[p] ^ h).bit_count(), p), default=None)
        if best is not None and (kept_hashes[best] ^ h).bit_count() <= max_distance:
            removed.append(removal(row, "near_phash", match=kept_ids[best]))
            continue
        kept.append(row)
        for bucket, part in zip(buckets, parts):
            bucket.setdefault(part, []).append(len(kept_hashes))
        kept_hashes.append(h)
        kept_ids.append(row["id"])
    return kept, removed


def drop_semantic(
    rows: list[dict], threshold: float, block: int = 1024
) -> tuple[list[dict], list[dict]]:
    """Greedy semantic dedup: drop a row if its embedding is too close to a kept row.

    Embeddings are L2-normalized, so a dot product is the cosine. Rows with a
    null embedding (Track A, QA-only rows; see score.py) are always kept.

    The full (n, n) similarity matrix would be 230 GB at 240k rows, so it is
    computed `block` rows at a time, keeping only the earlier rows above the
    threshold. The greedy pass then drops a row if any of those earlier rows
    was kept; the match is the most similar kept one (earliest on a tie).
    """
    with_emb = [i for i, r in enumerate(rows) if r.get("embedding") is not None]
    if not with_emb:
        return rows, []
    emb = np.asarray([rows[i]["embedding"] for i in with_emb], dtype=np.float32)

    close_earlier: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # pos -> (positions, sims)
    for start in range(0, len(emb), block):
        stop = min(start + block, len(emb))
        sims = emb[start:stop] @ emb[:stop].T
        for local, pos in enumerate(range(start, stop)):
            cols = np.flatnonzero(sims[local, :pos] > threshold)
            if cols.size:
                close_earlier[pos] = (cols, sims[local, cols])

    kept_flag = np.ones(len(emb), dtype=bool)
    dropped: dict[int, int] = {}  # position in with_emb -> position of the kept match
    for pos, (cols, col_sims) in sorted(close_earlier.items()):
        alive = kept_flag[cols]
        if alive.any():
            best = int(np.argmax(np.where(alive, col_sims, -np.inf)))
            dropped[pos] = int(cols[best])
            kept_flag[pos] = False

    drop_rows = {with_emb[pos]: with_emb[match] for pos, match in dropped.items()}
    kept = [r for i, r in enumerate(rows) if i not in drop_rows]
    removed = [
        removal(rows[i], "semantic_siglip", match=rows[m]["id"]) for i, m in drop_rows.items()
    ]
    return kept, removed


def run(cfg: dict) -> dict:
    start = time.time()
    dcfg = cfg[STAGE]
    rows, in_version = read_rows(cfg["dataset_uri"], INPUT_TAG)

    kept, removed_exact = drop_exact(rows)
    kept, removed_near = drop_near(
        kept, dcfg["phash_max_distance"], set(dcfg["phash_skip_sources"])
    )
    removed = removed_exact + removed_near  # semantic dedup runs in score.py

    ds = write_rows(kept, cfg["dataset_uri"], STAGE_TAGS[STAGE])
    stats = {
        "input_version": in_version,
        "input_tag": INPUT_TAG,
        "output_version": ds.version,
        "output_tag": STAGE_TAGS[STAGE],
        "rows_in": len(rows),
        "rows_out": len(kept),
        "semantic_dedup": "runs in stage 5 (score), after embeddings exist",
        "seconds": round(time.time() - start, 2),
    }
    return write_stats(cfg, STAGE, stats, removed, ImageStore(cfg["images_uri"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: exact and near-duplicate removal.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    stats = run(load_config(parser.parse_args().config))
    print(f"dedup: {stats['rows_in']} -> {stats['rows_out']} rows {stats['removed_by_reason']}")


if __name__ == "__main__":
    main()

"""Duplicates and moments: what counts as one photo, and what counts as one event.

A library holds the same picture more than once (exports, edits, copies) and bursts of
near-identical shots. Counting each file would let a single burst decide the busiest
day. Two steps fix that, per year, over included items only (excluded screenshots and
documents are left alone):

1. Duplicates, with the same rules as the training pipeline (pipeline/dedup.py):
   - exact_sha256: identical bytes.
   - near_phash: pHash Hamming distance <= phash_max_distance (config.toml).
   Items are visited best quality first, so the kept copy is the best one. (The
   pipeline keeps the first row instead; for a personal library the sharper copy is
   the one worth showing.) A duplicate stores `duplicate_of` = the kept item's path.
2. Moments, over the kept items: sort by time; an item joins the open moment when it
   is within window_s of the moment's last item and its SigLIP embedding has cosine
   >= min_cosine with the moment's first item. The moment's representative is its
   best-quality item.

Both results are written into the index as columns: duplicate_of, duplicate_type,
moment_id and moment_representative.
"""

from pathlib import Path

import numpy as np

from cardinal import config

COLUMNS = ["duplicate_of", "duplicate_type", "moment_id", "moment_representative"]


def load_config() -> dict:
    return config.load()


def find_duplicates(rows: list[dict], max_distance: int) -> dict[str, tuple[str, str]]:
    """Map duplicate path -> (kept path, "exact_sha256" or "near_phash").

    Two passes, in the pipeline's order: exact copies first over all rows, then
    near copies over what is left.
    """
    order = sorted(rows, key=lambda r: (-(r["quality"] or 0.0), r["path"]))
    duplicates = {}
    kept_by_sha: dict[str, str] = {}
    for row in order:
        first = kept_by_sha.setdefault(row["sha256"], row["path"])
        if first != row["path"]:
            duplicates[row["path"]] = (first, "exact_sha256")

    kept_hashes = np.zeros(0, dtype=np.uint64)
    kept_paths: list[str] = []
    for row in order:
        if row["path"] in duplicates:
            continue
        h = np.uint64(int(row["phash"], 16))
        distances = np.bitwise_count(kept_hashes ^ h)
        if distances.size and distances.min() <= max_distance:
            duplicates[row["path"]] = (kept_paths[int(distances.argmin())], "near_phash")
            continue
        kept_hashes = np.append(kept_hashes, h)
        kept_paths.append(row["path"])
    return duplicates


def group_moments(rows: list[dict], window_s: float, min_cosine: float) -> list[list[dict]]:
    """Split rows into moments. Each moment is a list of rows in time order."""
    moments: list[list[dict]] = []
    for row in sorted(rows, key=lambda r: (r["captured_at"], r["path"])):
        if moments:
            current = moments[-1]
            gap = (row["captured_at"] - current[-1]["captured_at"]).total_seconds()
            similar = _cosine(row["embedding"], current[0]["embedding"]) >= min_cosine
            if gap <= window_s and similar:
                current.append(row)
                continue
        moments.append([row])
    return moments


def _cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def annotate_rows(rows: list[dict], config: dict | None = None) -> dict[str, dict]:
    """The four moment columns for every path in rows."""
    config = config or load_config()
    out = {r["path"]: dict.fromkeys(COLUMNS) for r in rows}
    included = [r for r in rows if not r["excluded"]]
    duplicates = find_duplicates(included, config["dedup"]["phash_max_distance"])
    for path, (kept, kind) in duplicates.items():
        out[path].update(duplicate_of=kept, duplicate_type=kind)
    kept_rows = [r for r in included if r["path"] not in duplicates]
    moments = group_moments(kept_rows, config["moments"]["window_s"],
                            config["moments"]["min_cosine"])
    for moment_id, members in enumerate(moments):
        best = max(members, key=lambda r: (r["quality"] or 0.0, r["path"]))
        for row in members:
            out[row["path"]].update(moment_id=moment_id,
                                    moment_representative=row is best)
    return out


def write_moments(uri: Path) -> dict:
    """Compute duplicates and moments for one year table and store them. Aggregate stats."""
    import lance
    import pyarrow as pa

    from cardinal import store

    dataset = lance.dataset(str(uri))
    read_version = dataset.version
    rows = dataset.to_table(columns=["path", "excluded", "sha256", "phash", "quality",
                                     "captured_at", "embedding"]).to_pylist()
    values = annotate_rows(rows)
    paths = [r["path"] for r in rows]
    table = pa.table({
        "path": paths,
        "duplicate_of": pa.array([values[p]["duplicate_of"] for p in paths], pa.string()),
        "duplicate_type": pa.array([values[p]["duplicate_type"] for p in paths], pa.string()),
        "moment_id": pa.array([values[p]["moment_id"] for p in paths], pa.int32()),
        "moment_representative": pa.array([values[p]["moment_representative"] for p in paths],
                                          pa.bool_()),
    })
    kinds = [v["duplicate_type"] for v in values.values()]
    moments = {v["moment_id"] for v in values.values() if v["moment_id"] is not None}
    version = store.replace_columns(uri, table, f"moments-m{len(moments)}")
    return {"read_version": read_version, "version": version,
            "exact_sha256": kinds.count("exact_sha256"), "near_phash": kinds.count("near_phash"),
            "moments": len(moments)}

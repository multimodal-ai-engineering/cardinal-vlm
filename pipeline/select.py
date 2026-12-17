"""Stage 6: select.

Reads `scored` (and `validated` for v_raw), writes four tagged variants for
the data ablation:

| tag                | rows                                                    |
| ------------------ | ------------------------------------------------------- |
| v_raw              | `validated`, decontaminated, no dedup                   |
| v_dedup            | `scored`: exact, pHash and semantic dedup               |
| v_dedup_filter     | v_dedup minus rows that fail a score threshold          |
| v_dedup_filter_mix | v_dedup_filter downsampled to the source mixture        |

v_raw still goes through decontamination (`decontaminate.clean_rows`).
Training on eval images would make every variant's eval number wrong, and
the ablation is about dedup, filtering and mixing, not contamination. Its
score columns are null: score runs after dedup.

Image-text similarity has two forms:
- `thresholds.min_siglip_cos`: one cosine cut for every source (sample run).
- `siglip_cos_drop_fraction`: drop the lowest-scoring fraction of rows
  within each source (full run, maintainer decision Nov 25). One global cut fell
  mostly on Open Images: on the full run, 0.10 removed 46,570 rows, nearly all
  of them Localized Narratives, whose long text SigLIP truncates at 64 tokens.
  A per-source cut removes the same share of every source. Ties are broken by
  dataset order, so exactly floor(fraction * n) rows go (reason
  `filter_siglip_cos_low_pct`). A removed.png grid is saved per source.
  With `siglip_cut_rows: caption_only` (broadened stage 2) the cut removes
  only the caption of a row that has other turns (see cut_captions_only).

Thresholds skip `skip_sources` (Track A): its SigLIP scores are null (see
score.py), and 64 px synthetic scenes would fail every photo threshold.

Mixing only downsamples. Each source keeps `weight * total` rows, with the
largest total that needs no source to repeat rows. Upsampling would copy
rows, which a reader of the variant could mistake for dedup failures.
Sources missing from `mixture` get weight 0.

With `mixture_caps: true` (v0.3 documents) each value is a row cap for its
source instead of a weight: a source keeps min(available, cap) rows, and no
source's count changes another's. Used where the rows left after validate
are not known when the config is written (the lifted aspect-ratio cap), so
a source with fewer rows than expected cannot shrink the others.

    uv run python -m pipeline.select --config configs/pipeline.yaml
"""

import argparse
import random
import time
from collections import Counter

from pipeline import decontaminate
from pipeline.common import (
    STAGE_TAGS,
    VARIANTS,
    load_config,
    removal,
    save_removed_grid,
    stage_dir,
    write_stats,
)
from pipeline.lance_io import SCORED_SCHEMA, ImageStore, read_rows, write_rows

STAGE = "select"
INPUT_TAG = STAGE_TAGS["score"]

# (score column, threshold key, keep if) -- the first failed rule names the reason.
RULES = [
    ("siglip_cos", "min_siglip_cos", lambda v, t: v >= t),
    ("caption_tokens", "min_caption_tokens", lambda v, t: v >= t),
    ("caption_ttr", "min_caption_ttr", lambda v, t: v >= t),
    ("caption_stock_fraction", "max_caption_stock_fraction", lambda v, t: v <= t),
    ("sharpness", "min_sharpness", lambda v, t: v >= t),
    ("brightness", "min_brightness", lambda v, t: v >= t),
    ("brightness", "max_brightness", lambda v, t: v <= t),
    ("clipped_fraction", "max_clipped_fraction", lambda v, t: v <= t),
    ("min_side", "min_side", lambda v, t: v >= t),
]


def failed_rule(row: dict, thresholds: dict) -> str | None:
    for column, key, keep in RULES:
        value = row.get(column)
        if key not in thresholds:
            continue  # e.g. min_siglip_cos when the per-source cut is used instead
        if value is not None and not keep(value, thresholds[key]):
            return key
    return None


def apply_thresholds(rows: list[dict], scfg: dict) -> tuple[list[dict], list[dict]]:
    skip = set(scfg["skip_sources"])
    kept, removed = [], []
    for row in rows:
        reason = None if row["source"] in skip else failed_rule(row, scfg["thresholds"])
        if reason:
            removed.append(removal(row, f"filter_{reason}"))
        else:
            kept.append(row)
    return kept, removed


def drop_low_siglip(rows: list[dict], scfg: dict) -> tuple[list[dict], list[dict], dict]:
    """Drop the lowest `siglip_cos_drop_fraction` of rows by siglip_cos, per source.

    Returns (kept, removed, per-source counts and cutoffs).
    """
    fraction = scfg["siglip_cos_drop_fraction"]
    skip = set(scfg["skip_sources"])
    by_source: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        if row["source"] not in skip and row.get("siglip_cos") is not None:
            by_source.setdefault(row["source"], []).append(i)
    drop, summary = set(), {}
    for source, positions in sorted(by_source.items()):
        ranked = sorted(positions, key=lambda i: (rows[i]["siglip_cos"], i))
        k = int(fraction * len(ranked))
        drop.update(ranked[:k])
        summary[source] = {
            "scored_rows": len(ranked),
            "dropped": k,
            # highest dropped and lowest kept cosine: the cut sits between them
            "max_dropped_cos": round(rows[ranked[k - 1]]["siglip_cos"], 4) if k else None,
            "min_kept_cos": round(rows[ranked[k]]["siglip_cos"], 4) if k < len(ranked) else None,
        }
    if scfg.get("siglip_cut_rows", "all") == "caption_only":
        return cut_captions_only(rows, drop, summary)
    kept = [r for i, r in enumerate(rows) if i not in drop]
    removed = [removal(rows[i], "filter_siglip_cos_low_pct") for i in sorted(drop)]
    return kept, removed, summary


CAPTION_SCORES = ["siglip_cos", "caption_tokens", "caption_ttr", "caption_stock_fraction"]


def cut_captions_only(rows: list[dict], drop: set, summary: dict) -> tuple[list, list, dict]:
    """`siglip_cut_rows: caption_only` (broadened stage 2, maintainer decision Nov 27).

    The cosine scores the caption against the image, so the cut removes the
    caption and nothing else: a row that also has QA, dialog or other turns
    stays, without its caption turn and caption scores (so the caption
    thresholds no longer apply to it). A caption-only row is dropped.
    """
    kept, removed = [], []
    captions_dropped = 0
    for i, row in enumerate(rows):
        if i not in drop:
            kept.append(row)
        elif row.get("qa") not in (None, "[]"):
            kept.append(row | {"text": None, "captions": []} | {c: None for c in CAPTION_SCORES})
            captions_dropped += 1
        else:
            removed.append(removal(row, "filter_siglip_cos_low_pct"))
    summary["_caption_only"] = {"rows_kept_without_caption": captions_dropped,
                                "caption_only_rows_dropped": len(removed)}  # fmt: skip
    return kept, removed, summary


def removed_by_source(removed: list[dict], source_of: dict) -> dict:
    """reason -> source -> rows, to see whether a filter falls mostly on one source."""
    out: dict[str, dict[str, int]] = {}
    for r in removed:
        counts = out.setdefault(r["reason"], {})
        counts[source_of[r["id"]]] = counts.get(source_of[r["id"]], 0) + 1
    return out


def save_source_grids(cfg: dict, removed: list[dict], source_of: dict, images) -> list[str]:
    """One removed.png per source for the per-source similarity cut."""
    paths = []
    for source in sorted({source_of[r["id"]] for r in removed}):
        path = stage_dir(cfg, STAGE) / f"removed_siglip_{source}.png"
        save_removed_grid([r for r in removed if source_of[r["id"]] == source], path, images)
        paths.append(str(path))
    return paths


def mixture_counts(available: Counter, weights: dict) -> dict:
    """Rows to keep per source so shares match `weights` without repeating rows."""
    active = {s: w for s, w in weights.items() if w > 0 and available[s] > 0}
    if not active:
        return {}
    total_weight = sum(active.values())
    shares = {s: w / total_weight for s, w in active.items()}
    total = min(available[s] / share for s, share in shares.items())
    return {s: min(available[s], round(total * share)) for s, share in shares.items()}


def capped_counts(available: Counter, caps: dict) -> dict:
    """Rows to keep per source: min(available, cap); sources without a cap get 0."""
    return {s: min(available[s], cap) for s, cap in caps.items() if cap > 0 and available[s] > 0}


def apply_mixture(
    rows: list[dict], weights: dict, seed: int, caps: bool = False
) -> tuple[list[dict], list[dict]]:
    available = Counter(r["source"] for r in rows)
    counts = capped_counts(available, weights) if caps else mixture_counts(available, weights)
    rng = random.Random(seed)
    keep_ids = set()
    for source, n in counts.items():
        ids = [r["id"] for r in rows if r["source"] == source]
        keep_ids.update(rng.sample(ids, n))
    kept = [r for r in rows if r["id"] in keep_ids]  # dataset order is kept
    removed = [removal(r, "mix_downsample") for r in rows if r["id"] not in keep_ids]
    return kept, removed


def raw_variant(cfg: dict) -> tuple[list[dict], int]:
    rows, version = read_rows(cfg["dataset_uri"], STAGE_TAGS["validate"])
    decontaminate.add_eval_side_facts(rows, cfg)  # no-op unless `eval_side` is set
    manifest = decontaminate.build_manifest(cfg)
    kept, _, _ = decontaminate.clean_rows(rows, manifest, cfg)
    return kept, version


def run(cfg: dict) -> dict:
    start = time.time()
    scfg = cfg[STAGE]
    uri = cfg["dataset_uri"]
    scored, in_version = read_rows(uri, INPUT_TAG)
    raw, raw_input_version = raw_variant(cfg)

    candidates, removed_siglip, siglip_summary = scored, [], None
    if "siglip_cos_drop_fraction" in scfg:
        candidates, removed_siglip, siglip_summary = drop_low_siglip(scored, scfg)
    filtered, removed_filter = apply_thresholds(candidates, scfg)
    removed_filter = removed_siglip + removed_filter
    mixed, removed_mix = apply_mixture(
        filtered, scfg["mixture"], cfg["seed"], scfg.get("mixture_caps", False)
    )
    source_of = {r["id"]: r["source"] for r in scored}
    images = ImageStore(cfg["images_uri"])

    rows_by_variant = dict(zip(VARIANTS, [raw, scored, filtered, mixed], strict=True))
    variants = {}
    for tag, rows in rows_by_variant.items():
        ds = write_rows(rows, uri, tag, schema=SCORED_SCHEMA)
        variants[tag] = {
            "version": ds.version,
            "rows": len(rows),
            "rows_by_source": dict(Counter(r["source"] for r in rows)),
        }

    stats = {
        "input_version": in_version,
        "input_tag": INPUT_TAG,
        "raw_input_version": raw_input_version,
        "output_version": variants[VARIANTS[-1]]["version"],
        "output_tag": VARIANTS[-1],
        "rows_in": len(scored),
        "rows_out": len(mixed),
        "variants": variants,
        "scored_rows_by_source": dict(Counter(r["source"] for r in scored)),
        "removed_by_reason_and_source": removed_by_source(removed_filter + removed_mix, source_of),
        "seconds": round(time.time() - start, 2),
    }
    if siglip_summary is not None:
        stats["siglip_cos_per_source"] = siglip_summary
        # Grids show every row below the cut, including rows that only lost their caption.
        uncaptioned = {r["id"] for r in candidates if r["text"] is None}
        stripped = [removal(r, "caption_below_cut") for r in scored
                    if r["text"] is not None and r["id"] in uncaptioned]  # fmt: skip
        stats["siglip_source_grids"] = save_source_grids(
            cfg, removed_siglip + stripped, source_of, images
        )
    return write_stats(cfg, STAGE, stats, removed_filter + removed_mix, images)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6: thresholds and mixture -> variants.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    stats = run(load_config(parser.parse_args().config))
    sizes = ", ".join(f"{tag}={v['rows']}" for tag, v in stats["variants"].items())
    print(f"select: {sizes} {stats['removed_by_reason']}")


if __name__ == "__main__":
    main()

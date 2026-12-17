"""How many rows each aspect-ratio cap keeps, per source. Read-only.

v0.2 stage 3 dropped every image with an aspect ratio above 3 at validate
(configs/pipeline_stage3_docs.yaml), most FinQA and TAT-QA pages among them.
v0.3 tiles with a budget of 9 tiles in any shape and lifts the cap to 9
(configs/pipeline_v03_docs.yaml). This counts, on the v0.2 ingest version
(tag `raw`, before validate), how many rows fall in each band, so the rows
a cap brings back are known before the v0.3 build runs. Width and height in
the table are those of the stored image; resizing keeps the aspect ratio.

    uv run python -m pipeline.aspect_report --config configs/pipeline_stage3_docs.yaml
    uv run modal run scripts/modal_pipeline.py --step aspects_v03
"""

import argparse
import json
from collections import Counter, defaultdict

import lance

from pipeline.common import load_config

BANDS = (3.0, 4.0, 6.0, 9.0)  # upper edges; the last band is "above 9"


def band(width: int, height: int) -> str:
    ratio = max(width, height) / max(1, min(width, height))
    lower = 1.0
    for upper in BANDS:
        if ratio <= upper:
            return f"{lower:g}-{upper:g}"
        lower = upper
    return f">{BANDS[-1]:g}"


def count_bands(rows: list[dict]) -> dict:
    """{source: {band: rows}} plus each source's total."""
    out: dict = defaultdict(Counter)
    for row in rows:
        if row["width"] and row["height"]:
            out[row["source"]][band(row["width"], row["height"])] += 1
        else:
            out[row["source"]]["no_size"] += 1
    return {s: dict(sorted(c.items())) | {"total": sum(c.values())} for s, c in sorted(out.items())}


def recovered(bands: dict, old_cap: float = 3.0, new_cap: float = 9.0) -> dict:
    """Rows per source with old_cap < ratio <= new_cap: what lifting the cap brings back
    (before dedup, decontaminate and select)."""
    out = {}
    for source, counts in bands.items():
        n = 0
        for name, rows in counts.items():
            if name in ("total", "no_size") or name.startswith(">"):
                continue
            lower, upper = (float(x) for x in name.split("-"))
            if lower >= old_cap and upper <= new_cap:
                n += rows
        out[source] = n
    return out


def run(dataset_uri: str, tag: str = "raw") -> dict:
    ds = lance.dataset(dataset_uri, version=tag)
    rows = ds.to_table(columns=["source", "width", "height"]).to_pylist()
    bands = count_bands(rows)
    return {"dataset_uri": dataset_uri, "tag": tag, "version": ds.version,
            "bands": bands, "recovered_3_to_9": recovered(bands)}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description="Rows per aspect-ratio band, per source.")
    parser.add_argument("--config", default="configs/pipeline_stage3_docs.yaml")
    parser.add_argument("--tag", default="raw")
    args = parser.parse_args()
    print(json.dumps(run(load_config(args.config)["dataset_uri"], args.tag), indent=2))


if __name__ == "__main__":
    main()

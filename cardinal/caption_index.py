"""`cardinal captions`: one caption per indexed item, for full-text search.

1. For each year table, caption the included items that have no caption yet,
   with the Track B model on this machine (cardinal/captions.py). Re-runs
   continue where the last one stopped; progress is saved every SAVE_EVERY items.
2. Write two columns as a new, tagged Lance version: `caption`, and
   `search_text`, the caption plus words the index already knows for certain:
   the theme label, the month, the weekday and the time of day. So "saturday
   beach" can match on the date as well as on the picture.
3. Build a full-text index on `search_text` with LanceDB OSS (native Lance FTS,
   no separate engine). `--query` then searches both the image embeddings and
   this text (query.py).

Captions stay in the index folder (~/.cardinal), like everything else, and
`cardinal forget` deletes them. Nothing is printed except counts.
"""

from pathlib import Path

SAVE_EVERY = 200
FTS_INDEX = "search_text_idx"


def search_text(row: dict, caption: str) -> str:
    """The caption plus the label and plain date words, lower case."""
    from cardinal.captions import time_of_day

    words = [caption, (row.get("label") or "").replace("_", " ")]
    when = row.get("captured_at")
    if when is not None:
        words += [f"{when:%B}", f"{when:%A}"]
        words.append(time_of_day(row).removeprefix("in the ").removeprefix("at "))
    return " ".join(w for w in words if w).lower()


def wanted(row: dict) -> bool:
    """Items a film or a search can show: not excluded, not a duplicate."""
    return not row.get("excluded") and not row.get("duplicate_of")


def read_rows(uri: Path) -> list[dict]:
    import lance

    dataset = lance.dataset(str(uri))
    names = set(dataset.schema.names)
    columns = [c for c in ("path", "media_type", "captured_at", "time_source", "duration_s",
                           "label", "excluded", "duplicate_of", "caption") if c in names]
    return dataset.to_table(columns=columns).to_pylist()


def save(uri: Path, rows: list[dict], captions: dict[str, str]) -> None:
    import pyarrow as pa

    from cardinal import store

    paths = [r["path"] for r in rows]
    caps = [captions.get(p) for p in paths]
    texts = [search_text(r, c) if c else None for r, c in zip(rows, caps)]
    table = pa.table({"path": paths, "caption": pa.array(caps, pa.string()),
                      "search_text": pa.array(texts, pa.string())})
    store.replace_columns(uri, table, "captions")


def build_text_index(uri: Path) -> None:
    """Full-text index on search_text through LanceDB, as a new tagged version."""
    from datetime import datetime

    import lance
    import lancedb
    from lancedb.index import FTS

    # A LanceDB folder is a directory of <name>.lance tables, which is what
    # ~/.cardinal/index already is: the year tables open as they are.
    table = lancedb.connect(str(uri.parent)).open_table(uri.stem)
    table.create_index("search_text", config=FTS(), replace=True, name=FTS_INDEX)
    dataset = lance.dataset(str(uri))
    dataset.tags.create(f"text-index-{datetime.now():%Y%m%dT%H%M%S}-v{dataset.version}",
                        dataset.version)


def caption_table(uri: Path, captioner, image_of, limit: int | None = None) -> dict:
    """Caption the missing items of one year table. Returns counts."""
    rows = read_rows(uri)
    captions = {r["path"]: r["caption"] for r in rows if r.get("caption")}
    todo = [r for r in rows if wanted(r) and not captions.get(r["path"])]
    if limit is not None:
        todo = todo[:limit]
    failed = 0
    for i, row in enumerate(todo, 1):
        try:
            captions[row["path"]] = captioner.caption(row, image_of(row))
        except (OSError, ValueError):  # unreadable file: skip it, keep going
            failed += 1
        if i % SAVE_EVERY == 0:
            save(uri, rows, captions)
            print(f"  {uri.stem}: {i} of {len(todo)} captioned", flush=True)
    if captions:
        save(uri, rows, captions)
        build_text_index(uri)
    return {"year": uri.stem, "captioned": len(todo) - failed, "failed": failed,
            "with_caption": sum(1 for r in rows if captions.get(r["path"]))}


def run_captions(year: int | None = None, limit: int | None = None, device: str = "auto") -> int:
    from cardinal import doc_model, store
    from cardinal.captions import TrackBCaptioner
    from cardinal.documentary import shot_image

    folder = doc_model.model_dir()
    if doc_model.missing_files(folder):
        print(f"error: no Track B model in {folder}; captions need it.")
        return 2
    tables = [t for t in store.year_tables() if year is None or t.stem == str(year)]
    if not tables:
        print("Nothing indexed" + (f" for {year}." if year else ". Run `cardinal index` first."))
        return 1
    captioner = TrackBCaptioner(doc_model.load(folder, doc_model.pick_device(device)))
    for uri in tables:
        stats = caption_table(uri, captioner, shot_image, limit)
        print(f"{stats['year']}: {stats['captioned']} captioned, {stats['failed']} unreadable, "
              f"{stats['with_caption']} items searchable by text")
    return 0

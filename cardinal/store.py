"""The local index: one Lance dataset per year under ~/.cardinal/index/<year>.lance.

Each `cardinal index` run writes a new Lance version and tags it, so an earlier index
can be checked out. A user's include choices are carried over from the previous version.
"""

from datetime import datetime
from pathlib import Path

from cardinal import paths


def schema(embedding_dim: int):
    import pyarrow as pa

    return pa.schema([
        ("path", pa.string()),
        ("year", pa.int32()),
        ("media_type", pa.string()),
        ("file_format", pa.string()),
        ("captured_at", pa.timestamp("us")),
        ("time_source", pa.string()),
        # GPS stays in this local file. Exports show city level only, and only if enabled.
        ("gps_lat", pa.float64()),
        ("gps_lon", pa.float64()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("duration_s", pa.float64()),
        ("sha256", pa.string()),
        ("phash", pa.string()),
        ("is_preview", pa.bool_()),
        ("camera_make", pa.string()),
        ("camera_model", pa.string()),
        ("screen_like", pa.bool_()),
        ("sharpness", pa.float32()),
        ("exposure", pa.float32()),
        ("quality", pa.float32()),
        ("label", pa.string()),
        ("label_prob", pa.float32()),
        ("excluded", pa.bool_()),
        ("exclude_reason", pa.string()),
        ("user_included", pa.bool_()),
        ("embedding", pa.list_(pa.float32(), embedding_dim)),
    ])


def year_tables() -> list[Path]:
    folder = paths.index_dir()
    return sorted(folder.glob("*.lance")) if folder.exists() else []


def read_table(uri: Path):
    import lance

    return lance.dataset(str(uri)).to_table()


def read_overrides() -> dict:
    import json

    path = paths.overrides_file()
    if not path.exists():
        return {"include": []}
    return json.loads(path.read_text())


def add_include_override(item_path: str) -> None:
    import json

    overrides = read_overrides()
    overrides["include"] = sorted(set(overrides["include"]) | {item_path})
    target = paths.overrides_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Write then rename, so a crash never leaves half a file.
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(overrides, indent=1) + "\n")
    tmp.replace(target)


def user_included_paths() -> set[str]:
    """Paths the user brought back with `cardinal include`.

    The overrides file is the record. The index column is read too, so includes made
    before the overrides file existed are not lost.
    """
    kept = set(read_overrides()["include"])
    for uri in year_tables():
        table = read_table(uri).select(["path", "user_included"]).to_pylist()
        kept.update(row["path"] for row in table if row["user_included"])
    return kept


def write_year(year: int, rows: list[dict], embedding_dim: int, replace_under: Path) -> int:
    """Replace this year's rows under `replace_under` with `rows`. Returns the new version."""
    import lance
    import pyarrow as pa

    uri = paths.year_table(year)
    new = pa.Table.from_pylist(rows, schema=schema(embedding_dim))
    if uri.exists():
        # Keep rows from other folders so indexing a second folder does not drop the first.
        old = read_table(uri)
        prefix = str(replace_under).rstrip("/") + "/"
        keep = [not p.startswith(prefix) for p in old.column("path").to_pylist()]
        # Derived columns (themes, moments) are dropped here and rebuilt from the new rows.
        old = old.select(new.schema.names).filter(pa.array(keep)).cast(new.schema)
        new = pa.concat_tables([old, new])
    uri.parent.mkdir(parents=True, exist_ok=True)
    mode = "overwrite" if uri.exists() else "create"
    dataset = lance.write_dataset(new, str(uri), mode=mode, commit_message="cardinal index")
    dataset.tags.create(f"index-{datetime.now():%Y%m%dT%H%M%S}-v{dataset.version}",
                        dataset.version)
    return dataset.version


def excluded_items() -> list[tuple[str, str]]:
    items = []
    for uri in year_tables():
        rows = read_table(uri).select(["path", "excluded", "exclude_reason"]).to_pylist()
        items.extend((r["path"], r["exclude_reason"]) for r in rows if r["excluded"])
    return sorted(items)


def include(path: str) -> bool:
    """Mark one item as included. Returns False if the path is not in the index."""
    import lance

    quoted = path.replace("'", "''")
    for uri in year_tables():
        dataset = lance.dataset(str(uri))
        if dataset.count_rows(filter=f"path = '{quoted}'"):
            dataset.update({"excluded": "false", "user_included": "true"},
                           where=f"path = '{quoted}'")
            add_include_override(path)
            return True
    return False


def replace_columns(uri: Path, table, tag_prefix: str) -> int:
    """Write derived columns (keyed by `path`) into a year table as a new, tagged version.

    Themes and moments are derived from other columns, so each run replaces them
    whole: drop the old columns if present, then join the new ones on path.
    """
    import lance

    dataset = lance.dataset(str(uri))
    old = [name for name in table.schema.names if name != "path" and name in dataset.schema.names]
    if old:
        dataset.drop_columns(old)
    dataset.merge(table, "path")
    dataset = lance.dataset(str(uri))
    dataset.tags.create(f"{tag_prefix}-{datetime.now():%Y%m%dT%H%M%S}-v{dataset.version}",
                        dataset.version)
    return dataset.version

"""Read and write pipeline versions: one image table, one stage table.

Image bytes are written once, by ingest, to the `images` table, keyed by
sha256. Every stage table version (`raw` through the variants) holds metadata
and the sha256 key only. Before this split each tagged version held its own
copy of every image (2.7 GB for the 2k sample, nine versions).

Every stage works the same way:

    rows = read_rows(uri, tag="raw")        # one tagged version in, no bytes
    data = images.get([r["sha256"] for r in rows])  # pixels, only if needed
    ...filter rows...
    write_rows(rows, uri, tag="validated")  # the next version out, tagged

The dataset keeps every version, so `lance.dataset(uri, version="raw")` still
returns the ingest output after later stages run.

API notes (pylance 14.0.3; checked against the installed docstrings and the
pages named below):
- Blob columns: `lance.blob_field` / `lance.blob_array` declare and build a
  Blob v2 column. Docs: docs.lancedb.com/tables/multimodal ("Blob v2") and
  lancedb.com/blog/lance-blob-v2. The older `lance-encoding:blob` field
  metadata is the legacy V1 form and is not used here.
- Reading blobs: `LanceDataset.read_blobs(column, indices=..., preserve_order=True)`
  returns `(row_address, bytes)` pairs. `take_blobs` returns file-like `BlobFile`
  handles instead, which suits partial reads (video) more than whole images.
  Docs: lancedb.github.io/lance/api/python/LanceDataset.take_blobs.html and the
  `read_blobs` docstring.
- Versions and tags: `lance.dataset(uri, version=<int or tag name>)` checks out
  a version; `ds.tags.create(name, version)` fails if the tag exists, so
  re-runs call `ds.tags.update`. Docs: lancedb.github.io/lance (Tags and
  versioning) and the `Tags` docstrings.
- Why overwrite instead of `ds.delete(...)`: a write from a handle opened at
  an old version or tag commits on top of the latest version, not the one
  checked out. It is rebased over compatible commits and raises "Incompatible
  transaction" after an overwrite (tested on 14.0.3 and 15.0.0; intended
  upstream, see lance-format/lance#3430). Re-running one stage with deletes
  would act on the wrong input or fail. Overwrite writes exactly the rows we
  pass in as a new version.
- Image lookup by key: `ImageStore` scans the `sha256` column once into a
  dict of sha256 -> row index, then calls `read_blobs(indices=...)`. Indices
  are positions, "stable within one snapshot" (lance.org/guide/blob/,
  "Read complete payloads by row indices"), so the store pins one version of
  the image table. `take` by position is the random-read path the guide
  recommends for ML sampling (lance.org/guide/read_and_write/#random-read).
  A filtered scan (`sha256 IN (...)`) per batch would also work but needs a
  scalar index to avoid a full scan; the dict is simpler at this size
  (~70 bytes per key, ~30 MB at 400k rows).
- Primary key: the field metadata `lance-schema:unenforced-primary-key` marks
  `sha256` as the key (pylance 14.0.3 `merge_insert` and `mem_wal_writer`
  docstrings). Lance does not enforce it, so `write_images` drops repeated
  hashes itself.
"""

from pathlib import Path

import lance
import pyarrow as pa

IMAGE_COLUMN = "image"
IMAGES_TAG = "images"

# One row per distinct image. `image` holds the encoded file bytes (PNG or
# JPEG), never decoded pixels. source, license and url are those of the first
# row that brought the image in.
IMAGES_SCHEMA = pa.schema(
    [
        pa.field(
            "sha256",
            pa.string(),
            nullable=False,
            metadata={"lance-schema:unenforced-primary-key": "true"},
        ),
        lance.blob_field(IMAGE_COLUMN),
        pa.field("width", pa.int32()),
        pa.field("height", pa.int32()),
        pa.field("source", pa.string()),
        pa.field("license", pa.string()),
        pa.field("url", pa.string()),
    ]
)

# Stage table rows. Column order is the schema order. `sha256` is the key
# into the images table; there is no image column.
SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("source_id", pa.int64()),
        pa.field("text", pa.string()),
        pa.field("captions", pa.list_(pa.string())),
        pa.field("qa", pa.string()),  # JSON list of [question, answer]
        pa.field("license", pa.string()),
        pa.field("license_url", pa.string()),
        pa.field("url", pa.string()),
        # Attribution and decontamination keys for the full sources (null on the sample).
        pa.field("author", pa.string()),
        pa.field("flickr_id", pa.string()),  # Flickr photo id, matched against eval images
        pa.field("sha256", pa.string()),
        pa.field("phash", pa.string()),  # 64-bit pHash as hex; null if undecodable
        pa.field("width", pa.int32()),
        pa.field("height", pa.int32()),
        # The downloaded file before it was resized (see fetch.py). Null when the
        # stored bytes are the downloaded bytes.
        pa.field("orig_sha256", pa.string()),
        pa.field("orig_width", pa.int32()),
        pa.field("orig_height", pa.int32()),
        pa.field("injected", pa.string()),  # why a test row was injected; null for real rows
    ]
)

EMBEDDING_DIM = 768  # SigLIP2 base image embedding width

# Columns added by stage 5 (score). Stages 1-4 write SCHEMA; stages 5-6 write
# SCORED_SCHEMA. Null means "not scored" (Track A skips SigLIP, see score.py).
SCORE_FIELDS = [
    pa.field("embedding", pa.list_(pa.float32(), EMBEDDING_DIM)),  # L2-normalized
    pa.field("siglip_cos", pa.float32()),  # cosine(image, `text`)
    pa.field("caption_tokens", pa.int32()),
    pa.field("caption_ttr", pa.float32()),  # type/token ratio
    pa.field("caption_stock_fraction", pa.float32()),
    pa.field("sharpness", pa.float32()),  # variance of the Laplacian
    pa.field("brightness", pa.float32()),  # mean luminance in [0, 1]
    pa.field("clipped_fraction", pa.float32()),  # pixels near pure black or white
    pa.field("min_side", pa.int32()),
]
SCORED_SCHEMA = pa.schema(list(SCHEMA) + SCORE_FIELDS)


def rows_to_table(rows: list[dict], schema: pa.Schema = SCHEMA) -> pa.Table:
    columns = {}
    for f in schema:
        values = [row.get(f.name) for row in rows]
        if f.name == IMAGE_COLUMN:
            columns[f.name] = lance.blob_array(values)
        else:
            columns[f.name] = pa.array(values, type=f.type)
    return pa.table(columns, schema=schema)


def write_rows(
    rows: list[dict], uri: str, tag: str, schema: pa.Schema = SCHEMA
) -> lance.LanceDataset:
    """Write rows as the next version of the dataset and tag it."""
    mode = "overwrite" if Path(uri).exists() else "create"
    ds = lance.write_dataset(rows_to_table(rows, schema), uri, mode=mode)
    set_tag(ds, tag, ds.version)
    return ds


def set_tag(ds: lance.LanceDataset, tag: str, version: int) -> None:
    if tag in ds.tags.list():
        ds.tags.update(tag, version)
    else:
        ds.tags.create(tag, version)


def read_rows(uri: str, tag: str) -> tuple[list[dict], int]:
    """Return all rows of the tagged version (metadata only), and its version number."""
    ds = lance.dataset(uri, version=tag)
    return ds.to_table().to_pylist(), ds.version


# ---------------------------------------------------------------------------
# Images table
# ---------------------------------------------------------------------------


def write_images(rows: list[dict], uri: str) -> tuple[lance.LanceDataset, int]:
    """Write each distinct image once, in first-seen order. Returns (dataset, repeats dropped)."""
    seen: set[str] = set()
    unique = []
    for row in rows:
        if row["sha256"] not in seen:
            seen.add(row["sha256"])
            unique.append(row)
    return write_rows(unique, uri, IMAGES_TAG, schema=IMAGES_SCHEMA), len(rows) - len(unique)


def write_images_stream(batches, uri: str) -> tuple[lance.LanceDataset, int, int]:
    """Like `write_images`, for an image set too large to hold in memory.

    `batches` yields lists of image rows (IMAGES_SCHEMA columns). They are
    written as one new version through a RecordBatchReader, so memory holds one
    batch at a time. Returns (dataset, images written, repeats dropped).
    """
    seen: set[str] = set()
    counts = {"written": 0, "repeats": 0}

    def record_batches():
        for batch in batches:
            unique = []
            for row in batch:
                if row["sha256"] in seen:
                    counts["repeats"] += 1
                    continue
                seen.add(row["sha256"])
                unique.append(row)
            counts["written"] += len(unique)
            if unique:
                yield from rows_to_table(unique, IMAGES_SCHEMA).to_batches()

    reader = pa.RecordBatchReader.from_batches(IMAGES_SCHEMA, record_batches())
    mode = "overwrite" if Path(uri).exists() else "create"
    ds = lance.write_dataset(reader, uri, schema=IMAGES_SCHEMA, mode=mode)
    set_tag(ds, IMAGES_TAG, ds.version)
    return ds, counts["written"], counts["repeats"]


class ImageStore:
    """Image bytes by sha256, from one pinned version of the images table."""

    def __init__(self, uri: str, version: int | str = IMAGES_TAG):
        self.ds = lance.dataset(uri, version=version)
        keys = self.ds.to_table(columns=["sha256"])["sha256"].to_pylist()
        self.index = {key: i for i, key in enumerate(keys)}

    @property
    def version(self) -> int:
        return self.ds.version

    def get(self, keys: list[str]) -> list[bytes]:
        """Bytes for each key, in the order given. A key may repeat."""
        # Read each image once, then hand it out for every repeat.
        wanted = sorted({self.index[k] for k in keys})
        blobs = self.ds.read_blobs(IMAGE_COLUMN, indices=wanted, preserve_order=True)
        by_index = {i: data for i, (_, data) in zip(wanted, blobs, strict=True)}
        return [by_index[self.index[k]] for k in keys]

    def iter_rows(self, rows: list[dict], batch_size: int = 256):
        """Yield (row, bytes) for every row, reading `batch_size` images at a time."""
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            yield from zip(batch, self.get([r["sha256"] for r in batch]), strict=True)


def drop_untagged_versions(uri: str) -> None:
    """Delete versions no tag points at, and their data files.

    Every stage overwrites, so each re-run leaves an old version behind.
    For the images table that is a full copy of the bytes. Tagged versions
    are kept. Docs: lance.org/guide/read_and_write/#cleanup-old-versions and the
    `cleanup_old_versions` docstring (`error_if_tagged_old_versions`).
    """
    from datetime import timedelta

    ds = lance.dataset(uri)
    ds.cleanup_old_versions(older_than=timedelta(0), error_if_tagged_old_versions=False)


def write_plain_table(table: pa.Table, uri: str, tag: str | None = None) -> lance.LanceDataset:
    """Write a table without blobs (eval manifest, packed rows), optionally tagged."""
    mode = "overwrite" if Path(uri).exists() else "create"
    ds = lance.write_dataset(table, uri, mode=mode)
    if tag:
        set_tag(ds, tag, ds.version)
    return ds

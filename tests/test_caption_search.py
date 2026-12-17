"""`cardinal captions` and text search through LanceDB, on a synthetic year table."""

from datetime import datetime

import lance
import numpy as np
import pyarrow as pa

from cardinal import caption_index, offline, query

DIM = 8


class FakeCaptioner:
    """Captions from the file name, so tests know what each item says."""

    def __init__(self):
        self.calls = 0

    def caption(self, row, image=None):
        self.calls += 1
        return "A dog on a beach." if "beach" in row["path"] else "A plate of food."


def make_year(tmp_path, n=40):
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(n, DIM)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    paths = [f"/photos/{'beach' if i == 7 else 'food'}_{i}.jpg" for i in range(n)]
    table = pa.table({
        "path": paths,
        "media_type": ["photo"] * n,
        "captured_at": pa.array([datetime(2026, 7, 4 + i % 20, 19, 30) for i in range(n)],
                                pa.timestamp("us")),
        "time_source": ["exif"] * n,
        "duration_s": pa.array([None] * n, pa.float64()),
        "label": ["food"] * n,
        "excluded": [i == 3 for i in range(n)],
        "duplicate_of": pa.array([None] * n, pa.string()),
        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(emb.ravel()), DIM),
    })
    uri = tmp_path / "index" / "2026.lance"
    lance.write_dataset(table, str(uri))
    return uri, emb


def test_search_text_has_caption_label_and_date_words():
    row = {"label": "food", "captured_at": datetime(2026, 7, 4, 19, 30), "time_source": "exif"}
    assert caption_index.search_text(row, "A plate of food.") == \
        "a plate of food. food july saturday evening"


def test_captions_are_written_resumed_and_indexed(tmp_path):
    uri, _ = make_year(tmp_path)
    captioner = FakeCaptioner()
    with offline.no_network():
        stats = caption_index.caption_table(uri, captioner, lambda row: None, limit=10)
    assert stats["captioned"] == 10 and captioner.calls == 10
    # A second run captions only what is still missing, and skips the excluded item.
    with offline.no_network():
        stats = caption_index.caption_table(uri, captioner, lambda row: None)
    assert captioner.calls == 39 and stats["with_caption"] == 39
    dataset = lance.dataset(str(uri))
    assert {"caption", "search_text"} <= set(dataset.schema.names)
    assert any(i.name == caption_index.FTS_INDEX for i in dataset.describe_indices())
    assert any(t.startswith("text-index-") for t in dataset.tags.list())


def test_query_finds_a_text_match_the_vectors_miss(tmp_path):
    uri, emb = make_year(tmp_path)
    with offline.no_network():
        caption_index.caption_table(uri, FakeCaptioner(), lambda row: None)
        # The query vector is item 0's own embedding, with a tight margin: by
        # pictures alone only item 0 matches. The text "beach" finds item 7.
        by_picture = query.search(uri, emb[0], top_k=5, margin=0.0, index_min_rows=10_000)
        both = query.search(uri, emb[0], top_k=5, margin=0.0, index_min_rows=10_000,
                            text="beach")
    beach = "/photos/beach_7.jpg"
    assert beach not in by_picture
    assert beach in both and set(by_picture) <= set(both)
    assert -1.0 <= both[beach] <= 1.0


def test_query_without_captions_is_vector_only(tmp_path):
    uri, emb = make_year(tmp_path)
    with offline.no_network():
        found = query.search(uri, emb[0], top_k=5, margin=0.0, index_min_rows=10_000,
                             text="beach")
    assert list(found) == ["/photos/food_0.jpg"]

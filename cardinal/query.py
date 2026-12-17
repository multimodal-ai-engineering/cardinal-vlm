"""`--query "race day"`: find the items that match a phrase, by picture and by text.

1. SigLIP's text side embeds "a photo of <query>." (the prompt the themes use).
2. Lance returns the top_k nearest image embeddings by cosine distance, among
   included items that are not duplicates.
3. Items more than `margin` below the best match are dropped, so a phrase with
   few matches gives a short list rather than a padded one.

4. If `cardinal captions` has run, LanceDB's full-text search also looks for the
   phrase in each item's caption and date words (caption_index.py). Items it
   finds join the vector matches, scored by their cosine similarity like the
   rest, so a match by text alone still has to fit the film's other scores.

Tables with at least index_min_rows rows get an IVF_FLAT vector index on the
embedding column the first time they are searched (a new, tagged Lance version).
Smaller tables are searched exactly with the same call; an index would not be
faster there.
"""

from datetime import datetime
from pathlib import Path

import numpy as np

INDEX_NAME = "embedding_idx"
FILTER = "excluded = false AND duplicate_of IS NULL"


def query_prompt(query: str) -> str:
    return f"a photo of {query.strip().rstrip('.')}."


def ensure_vector_index(uri: Path, min_rows: int) -> bool:
    """Build the IVF index if the table is big enough and has none. True if it exists."""
    import lance

    dataset = lance.dataset(str(uri))
    if any(INDEX_NAME == i.name for i in dataset.describe_indices()):
        return True
    rows = dataset.count_rows()
    if rows < min_rows:
        return False
    # About 1,000 vectors per partition; searched with 8 probes below.
    dataset.create_index("embedding", "IVF_FLAT", name=INDEX_NAME, metric="cosine",
                         target_partition_size=1000)
    dataset = lance.dataset(str(uri))
    dataset.tags.create(f"vector-index-{datetime.now():%Y%m%dT%H%M%S}-v{dataset.version}",
                        dataset.version)
    return True


def search(uri: Path, query_emb: np.ndarray, top_k: int, margin: float,
           index_min_rows: int, text: str | None = None) -> dict[str, float]:
    """path -> cosine similarity, for the items that match the query."""
    import lance

    indexed = ensure_vector_index(uri, index_min_rows)
    dataset = lance.dataset(str(uri))
    nearest = {"column": "embedding", "q": np.asarray(query_emb, dtype=np.float32),
               "k": top_k, "metric": "cosine", "use_index": indexed, "minimum_nprobes": 8}
    table = dataset.to_table(columns=["path", "_distance"], nearest=nearest,
                             filter=FILTER, prefilter=True)
    found = {p: 1.0 - float(d) for p, d in zip(table.column("path").to_pylist(),
                                                table.column("_distance").to_pylist())}
    if found:
        best = max(found.values())
        found = {p: s for p, s in found.items() if s >= best - margin}
    if text:
        found = {**text_matches(uri, query_emb, text, top_k), **found}
    return found


def text_matches(uri: Path, query_emb: np.ndarray, text: str, top_k: int) -> dict[str, float]:
    """path -> cosine similarity, for items whose search_text matches `text`.

    Empty when the table has no full-text index yet (`cardinal captions` builds it).
    """
    import lancedb

    from cardinal.caption_index import FTS_INDEX

    table = lancedb.connect(str(uri.parent)).open_table(uri.stem)
    if not any(i.name == FTS_INDEX for i in table.list_indices()):
        return {}
    rows = (table.search(text, query_type="fts", fts_columns="search_text")
            .where(FILTER, prefilter=True).select(["path", "embedding", "_score"]).limit(top_k).to_list())
    q = np.asarray(query_emb, dtype=np.float32)
    q = q / np.linalg.norm(q)
    found = {}
    for row in rows:
        e = np.asarray(row["embedding"], dtype=np.float32)
        found[row["path"]] = float(e @ q / np.linalg.norm(e))
    return found

"""Themes: group photos by their SigLIP embeddings, then name each group.

Steps, per year:
1. Take the image embeddings of included items (excluded screenshots and documents
   are left out, so they never become a theme).
2. Cluster them with spherical k-means. k comes from `choose_k` (see there).
3. Name each cluster by SigLIP zero-shot: the cluster's mean embedding against the
   fixed list in labels.txt. Labels describe scenes and activities, never people.
4. Write `theme_id` and `theme` into the year's Lance table as a new version and tag it.

The representative shot of a theme is its item with the best quality score; cards
pick it at read time (see CardIndex.best_of).
"""

import time
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

SEED = 0
KMEANS_ITERATIONS = 50
MIN_K, MAX_K = 2, 30


@dataclass
class Label:
    name: str
    kind: str  # outdoor, indoor or either


def load_labels(text: str | None = None) -> list[Label]:
    text = text or resources.files("cardinal").joinpath("labels.txt").read_text()
    labels = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, kind = (part.strip() for part in line.split("|"))
        labels.append(Label(name, kind))
    return labels


def prompt(label: Label) -> str:
    return f"a photo of {label.name}."


def choose_k(n: int) -> int:
    """k = sqrt(n / 2), clamped to [2, 30].

    sqrt(n/2) is an old rule of thumb for k-means. It grows slowly: 100 photos give
    7 groups, 1,000 give 22, and the cap keeps a large library to a list a person
    can read. Several clusters can get the same name; cards count by name.
    """
    if n < MIN_K:
        return n
    return int(min(MAX_K, max(MIN_K, round(np.sqrt(n / 2))), n))


def kmeans(x: np.ndarray, k: int, seed: int = SEED) -> np.ndarray:
    """Spherical k-means on unit vectors (cosine similarity). Returns a label per row."""
    rng = np.random.default_rng(seed)
    centers = x[_plus_plus_init(x, k, rng)]
    assign = np.full(len(x), -1)
    for _ in range(KMEANS_ITERATIONS):
        new_assign = np.argmax(x @ centers.T, axis=1)
        if np.array_equal(new_assign, assign):
            break
        assign = new_assign
        for c in range(k):
            members = x[assign == c]
            # An empty cluster keeps its old center rather than becoming NaN.
            if len(members):
                centers[c] = _unit(members.mean(axis=0))
    return assign


def _plus_plus_init(x: np.ndarray, k: int, rng) -> list[int]:
    # k-means++: spread the starting centers out, so results do not hinge on luck.
    chosen = [int(rng.integers(len(x)))]
    for _ in range(1, k):
        distance = 1.0 - np.max(x @ x[chosen].T, axis=1)
        distance = np.clip(distance, 0, None)
        if distance.sum() == 0:
            chosen.append(int(rng.integers(len(x))))
            continue
        chosen.append(int(rng.choice(len(x), p=distance / distance.sum())))
    return chosen


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(np.linalg.norm(v), 1e-12)


def name_clusters(x: np.ndarray, assign: np.ndarray, label_emb: np.ndarray,
                  labels: list[Label]) -> dict[int, str]:
    names = {}
    for c in np.unique(assign):
        centroid = _unit(x[assign == c].mean(axis=0))
        names[int(c)] = labels[int(np.argmax(label_emb @ centroid))].name
    return names


def assign_themes(embeddings: np.ndarray, label_emb: np.ndarray,
                  labels: list[Label]) -> tuple[np.ndarray, dict[int, str]]:
    x = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
    assign = kmeans(x, choose_k(len(x)))
    return assign, name_clusters(x, assign, label_emb, labels)


def load_embedder():
    """SigLIP for the label texts. Tests replace this function."""
    from cardinal.indexer import load_default_embedder

    return load_default_embedder()


def write_themes(uri: Path, label_emb: np.ndarray, labels: list[Label]) -> dict:
    """Cluster one year's table and store theme_id and theme. Returns aggregate stats."""
    import lance
    import pyarrow as pa

    from cardinal import store

    dataset = lance.dataset(str(uri))
    read_version = dataset.version
    # Duplicates (see moments.py) are left out so a copied photo does not pull a
    # cluster toward itself.
    has_dups = "duplicate_of" in dataset.schema.names
    table = dataset.to_table(columns=["path", "excluded", "embedding"]
                             + (["duplicate_of"] if has_dups else []))
    paths = table.column("path").to_pylist()
    dups = table.column("duplicate_of").to_pylist() if has_dups else [None] * len(paths)
    keep = [not e and d is None for e, d in zip(table.column("excluded").to_pylist(), dups)]
    kept_paths = [p for p, k in zip(paths, keep) if k]
    theme_id: dict[str, int] = {}
    theme: dict[str, str] = {}
    names: dict[int, str] = {}
    if kept_paths:
        emb = np.asarray(table.filter(pa.array(keep)).column("embedding").to_pylist(),
                         dtype=np.float32)
        assign, names = assign_themes(emb, label_emb, labels)
        for path, c in zip(kept_paths, assign):
            theme_id[path], theme[path] = int(c), names[int(c)]

    new = pa.table({
        "path": paths,
        "theme_id": pa.array([theme_id.get(p) for p in paths], pa.int32()),
        "theme": pa.array([theme.get(p) for p in paths], pa.string()),
    })
    version = store.replace_columns(uri, new, f"themes-k{len(names)}")
    return {"read_version": read_version, "version": version, "items": len(kept_paths),
            "clusters": len(names), "named_themes": len(set(names.values()))}


def run_themes(year_uris: list[Path], embedder=None) -> dict:
    started = time.perf_counter()
    labels = load_labels()
    embedder = embedder or load_embedder()
    label_emb = embedder.embed_texts([prompt(label) for label in labels])
    loaded = time.perf_counter()
    stats = {uri.stem: write_themes(uri, label_emb, labels) for uri in year_uris}
    return {"years": stats, "seconds": {"load_model": round(loaded - started, 2),
                                        "cluster_and_write": round(time.perf_counter() - loaded, 2)}}

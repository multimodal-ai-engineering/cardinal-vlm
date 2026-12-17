"""A thin, read-only view of the index for cards.

Cards get a CardIndex, never the Lance dataset, so a card cannot change the index.
Rows are read-only mappings with the index columns (see store.schema) plus `theme_id`,
`theme` and, when places are on, `city`. Embeddings and GPS coordinates are left out:
no card needs them, and a card should not be able to print coordinates.

Time: an item's `captured_at` comes from its metadata, or from the file's mtime when
there is none (`time_source == "mtime"`). The mtime is often an export or copy date,
so cards that talk about dates use `dated()`, which leaves those items out.

Duplicates and moments (see moments.py): `items()` leaves duplicates out, so a copied
photo counts once. A moment is a burst of near-identical shots; `moments(rows)` keeps
one row per moment, its best-quality shot. Cards that count events count moments.
"""

from collections import Counter
from types import MappingProxyType

from cardinal import places, themes

HIDDEN_COLUMNS = {"embedding", "gps_lat", "gps_lon"}


class CardIndex:
    def __init__(self, rows_by_year: dict[int, list[dict]], year: int,
                 places_enabled: bool = False, labels: list | None = None):
        self.year = year
        self.places_enabled = places_enabled
        self.labels = labels if labels is not None else themes.load_labels()
        self._rows = {y: self._prepare(rows) for y, rows in rows_by_year.items()}

    def _prepare(self, rows: list[dict]) -> tuple:
        cities = [None] * len(rows)
        if self.places_enabled:
            located = [i for i, r in enumerate(rows) if r.get("gps_lat") is not None]
            found = places.nearest_cities([(rows[i]["gps_lat"], rows[i]["gps_lon"])
                                           for i in located])
            for i, city in zip(located, found):
                cities[i] = city
        out = []
        for row, city in zip(rows, cities):
            clean = {k: v for k, v in row.items() if k not in HIDDEN_COLUMNS}
            clean.setdefault("theme", None)
            clean["city"] = city
            out.append(MappingProxyType(clean))
        return tuple(out)

    # Years

    def years(self) -> list[int]:
        return sorted(self._rows)

    def has_year(self, year: int) -> bool:
        return bool(self._rows.get(year))

    # Items

    def all_rows(self, year: int | None = None) -> tuple:
        """Every row of a year, excluded ones too."""
        return self._rows.get(self.year if year is None else year, ())

    def items(self, year: int | None = None) -> list:
        """Included items, duplicates left out. Excluded screenshots and documents too."""
        return [r for r in self.all_rows(year)
                if not r["excluded"] and r.get("duplicate_of") is None]

    def duplicates(self, year: int | None = None, kind: str | None = None) -> list:
        return [r for r in self.all_rows(year) if r.get("duplicate_of") is not None
                and (kind is None or r["duplicate_type"] == kind)]

    def moments(self, rows: list) -> list:
        """One row per moment among rows: the moment's best-quality shot."""
        best = {}
        for row in rows:
            # An index from before moments existed: every item is its own moment.
            key = row["path"] if row.get("moment_id") is None else row["moment_id"]
            if key not in best or (row["quality"] or 0.0) > (best[key]["quality"] or 0.0):
                best[key] = row
        return list(best.values())

    def excluded(self, year: int | None = None, reason: str | None = None) -> list:
        return [r for r in self.all_rows(year)
                if r["excluded"] and (reason is None or r["exclude_reason"] == reason)]

    def dated(self, rows: list) -> list:
        """Rows whose capture time came from metadata, not file mtime."""
        return [r for r in rows if r["time_source"] != "mtime"]

    def photos(self, year: int | None = None) -> list:
        return [r for r in self.items(year) if r["media_type"] == "photo"]

    def videos(self, year: int | None = None) -> list:
        """Videos, plus video still frames whose video is not in the index."""
        items = self.items(year)
        stems = {_stem(r["path"]) for r in items if r["media_type"] == "video"}
        return [r for r in items if r["media_type"] == "video"
                or (r["media_type"] == "video_preview" and _preview_stem(r["path"]) not in stems)]

    # Themes and places

    def theme_counts(self, year: int | None = None) -> Counter:
        """Moments per theme: a burst of ten shots of the sea counts once."""
        return Counter(r["theme"] for r in self.moments(self.items(year)) if r["theme"])

    def in_theme(self, names: set[str], year: int | None = None) -> list:
        return [r for r in self.items(year) if r["theme"] in names]

    def label_kind(self, name: str) -> str | None:
        return next((label.kind for label in self.labels if label.name == name), None)

    def city_counts(self, year: int | None = None) -> Counter:
        return Counter(r["city"] for r in self.items(year) if r["city"])

    # Pictures

    def best_of(self, rows: list):
        """The row with the best quality score that can be shown as a still image."""
        stills = [r for r in rows if r["media_type"] in ("photo", "video_preview")]
        return max(stills, key=lambda r: r["quality"] or 0.0, default=None)


def _stem(path: str) -> str:
    return path.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def _preview_stem(path: str) -> str:
    stem = _stem(path)
    return stem[: -len("_preview")] if stem.lower().endswith("_preview") else stem


def load(year: int | None = None, places_enabled: bool = False) -> CardIndex:
    """Read every year table (previous years feed the "firsts" card)."""
    import lance

    from cardinal import store

    rows_by_year = {}
    for uri in store.year_tables():
        dataset = lance.dataset(str(uri))
        columns = [c for c in dataset.schema.names if c != "embedding"]
        rows_by_year[int(uri.stem)] = dataset.to_table(columns=columns).to_pylist()
    if not rows_by_year:
        raise SystemExit("The index is empty. Run `cardinal index <folder>` first.")
    chosen = year if year is not None else max(rows_by_year)
    if chosen not in rows_by_year:
        raise SystemExit(f"No index for {chosen}. Indexed years: {sorted(rows_by_year)}")
    return CardIndex(rows_by_year, chosen, places_enabled)

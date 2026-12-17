# Writing a card

A card is one Python file in `cardinal/cards/`. It has one function, `card(index)`, that returns the card's data as a dict. `cardinal cards` finds the file, calls the function and draws the result as a 1080x1920 PNG. You do not register anything.

`index` is a read-only `CardIndex` (`cardinal/card_index.py`). Useful methods:

- `index.year`, `index.has_year(y)`
- `index.items()`: included photos and videos, duplicates left out; `index.photos()`, `index.videos()`
- `index.moments(rows)`: one row per moment (a burst of similar shots), its best shot
- `index.duplicates(kind="exact_sha256")`: copies that are not counted
- `index.excluded(reason="screenshot")`: items the filter left out
- `index.dated(rows)`: only rows whose capture time came from metadata
- `index.theme_counts()`, `index.in_theme({"the ocean"})`, `index.label_kind(name)`
- `index.city_counts()`: empty unless the user passed `--places`
- `index.best_of(rows)`: the row with the best quality score

Each row is a read-only mapping with `captured_at`, `media_type`, `theme`, `quality`, `duration_s` and more. GPS and embeddings are not visible to cards.

Return a dict with `title` and any of `headline`, `lines`, `images` (`[{"path": ..., "caption": ...}]`) and `note`. Return `{"skip": "reason"}` when the card has nothing to show. Set `ORDER` to place the card in the deck (default 100).

A complete example, `cardinal/cards/sunsets.py`:

```python
"""Sunset photos taken in the evening."""

ORDER = 150


def card(index):
    rows = [r for r in index.dated(index.in_theme({"sunsets"}))
            if r["captured_at"].hour >= 17]
    if not rows:
        return {"skip": "no evening sunset photos"}
    best = index.best_of(rows)
    return {
        "title": "Sunsets",
        "headline": f"{len(rows)} sunset photos after 5 pm",
        "images": [{"path": best["path"], "caption": ""}],
        "note": "Counts photos in the theme 'sunsets' taken at 17:00 or later.",
    }
```

Run it with `uv run cardinal cards --only sunsets`. Theme names come from `cardinal/labels.txt`. Every number on a card must come from the index, and the note should say how it was computed. Write a test in `tests/test_cardinal_cards.py` against the synthetic index there.

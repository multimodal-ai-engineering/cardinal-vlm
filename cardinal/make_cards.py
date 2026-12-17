"""`cardinal cards`: rebuild themes, run every card plugin, render each to a PNG.

Output goes to ~/.cardinal/out/cards/ (inside the one folder `cardinal forget`
deletes). The printed summary and the run log hold card ids, status and timings
only, never a card's content, so they are safe to keep.
"""

import json
import sys
import time
from datetime import datetime

from cardinal import card_index, moments, paths, render, store, themes
from cardinal.cards import discover


def run_one(card, index) -> tuple[dict | None, str | None]:
    """Run one card. Returns (data, skip_reason)."""
    data = card.run(index)
    if data is None:
        return None, "nothing to show"
    if "skip" in data:
        return None, data["skip"]
    return data, None


def run_cards(year: int | None = None, places_enabled: bool = False,
              only: set[str] | None = None, embedder=None, out=None) -> dict:
    out = out or sys.stdout
    started = time.perf_counter()
    # Moments first: themes skip duplicates, and `cardinal include` may have changed
    # which items count since the last index run.
    moment_stats = {uri.stem: moments.write_moments(uri) for uri in store.year_tables()}
    theme_stats = themes.run_themes(store.year_tables(), embedder)
    index = card_index.load(year, places_enabled)
    loaded = time.perf_counter()

    folder = paths.cards_out_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):  # a card skipped this time must not linger
        old.unlink()

    results = []
    for n, card in enumerate(discover(), start=1):
        if only and card.id not in only:
            continue
        t0 = time.perf_counter()
        data, reason = run_one(card, index)
        if data is not None:
            render.render(data, folder / f"{n:02d}_{card.id}.png", footer=f"Cardinal {index.year}")
        seconds = round(time.perf_counter() - t0, 3)
        results.append({"card": card.id, "status": "skipped" if reason else "rendered",
                        "reason": reason, "seconds": seconds})
        status = f"skipped ({reason})" if reason else "rendered"
        print(f"  {card.id:<20} {status:<45} {seconds:6.2f} s", file=out)

    year_stats = theme_stats["years"].get(str(index.year), {})
    stats = {
        "year": index.year,
        "places": places_enabled,
        "theme_clusters": year_stats.get("clusters"),
        "named_themes": year_stats.get("named_themes"),
        "moments": moment_stats.get(str(index.year), {}),
        "cards": results,
        "seconds": {**theme_stats["seconds"], "load_index": round(loaded - started, 2),
                    "total": round(time.perf_counter() - started, 2)},
    }
    record_stats(stats)
    rendered = sum(r["status"] == "rendered" for r in results)
    print(f"Rendered {rendered} of {len(results)} cards to {folder}"
          f" in {stats['seconds']['total']} s ({stats['theme_clusters']} theme clusters)",
          file=out)
    return stats


def record_stats(stats: dict) -> None:
    run_dir = paths.runs_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    entry = {"command": "cards", "at": datetime.now().isoformat(timespec="seconds"), **stats}
    with open(run_dir / "cards.jsonl", "a") as handle:
        handle.write(json.dumps(entry) + "\n")

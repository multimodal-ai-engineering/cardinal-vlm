"""Which shots go in the film, in which act and in which order. No pixels here.

Read top to bottom:
1. Candidates: included items, duplicates left out, one per moment (its best
   shot), video stills left out when their video is in the index, videos too
   short to use left out.
2. Acts: three spans of the year, cut at season boundaries (March 1, June 1,
   September 1, December 1). Of the possible cuts, the one with the most even
   acts wins, as long as each act holds at least MIN_ACT_SHARE of the candidates.
   A year that does not split that way (say, all photos from one summer) is cut
   into three equal runs instead. Fewer than 3 * MIN_ACT_SHOTS candidates make
   one act.
3. Scores: each candidate gets a base score, a weighted sum of components
   (config.toml film.score): quality, resolution, video, and query similarity
   for a --query film.
4. Picking, per act: greedy. Each pick lowers the score of the remaining shots
   in the same theme (theme_diversity) and from the same day (same_day), so one
   beach day cannot fill an act. Take 2 and later add seeded noise to the base
   scores, so each take picks other shots, and the same take always picks the same.
5. Order: take 1 is in time order. Later takes choose, per act, time order or
   grouped by theme (groups in order of their first shot).

Every candidate's components, penalty and pick status go into `explain`, which
`--explain` writes to a local file.
"""

import calendar
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

SEASON_STARTS = (3, 6, 9, 12)  # months; the same cut points in either hemisphere
MIN_ACT_SHARE = 0.15
MIN_ACT_SHOTS = 3
ORDER_NAMES = ("time", "theme")


@dataclass
class Act:
    number: int  # 1-based
    span: str  # "March to May"
    candidates: list
    shots: list = field(default_factory=list)
    title: str = ""
    order: str = "time"


@dataclass
class Storyboard:
    acts: list
    explain: list

    def shots(self) -> list:
        return [shot for act in self.acts for shot in act.shots]


# 1. Candidates


def _stem(path: str) -> str:
    return path.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def candidates(rows: list[dict], min_video_s: float) -> list[dict]:
    items = [r for r in rows if not r["excluded"] and r.get("duplicate_of") is None]
    video_stems = {_stem(r["path"]) for r in items if r["media_type"] == "video"}
    usable = []
    for row in items:
        if row["media_type"] == "video" and (row.get("duration_s") or 0.0) < min_video_s:
            continue
        if (row["media_type"] == "video_preview"
                and _stem(row["path"]).removesuffix("_preview") in video_stems):
            continue
        usable.append(row)
    best = {}
    for row in usable:
        key = row["path"] if row.get("moment_id") is None else row["moment_id"]
        if key not in best or (row["quality"] or 0.0, row["path"]) > (
                best[key]["quality"] or 0.0, best[key]["path"]):
            best[key] = row
    return sorted(best.values(), key=lambda r: (r["captured_at"], r["path"]))


# 2. Acts


def month_span(rows: list[dict]) -> str:
    first, last = rows[0]["captured_at"], rows[-1]["captured_at"]
    if (first.year, first.month) == (last.year, last.month):
        return calendar.month_name[first.month]
    return f"{calendar.month_name[first.month]} to {calendar.month_name[last.month]}"


def _season_cuts(rows: list[dict]) -> list[int] | None:
    """Indices that cut rows into three acts at season starts, or None."""
    year = rows[0]["captured_at"].year
    starts = [datetime(year, month, 1) for month in SEASON_STARTS]
    index_at = [sum(r["captured_at"] < start for r in rows) for start in starts]
    n, best, best_cuts = len(rows), None, None
    for i in range(len(starts)):
        for j in range(i + 1, len(starts)):
            cuts = [index_at[i], index_at[j]]
            sizes = [cuts[0], cuts[1] - cuts[0], n - cuts[1]]
            if min(sizes) < max(1, MIN_ACT_SHARE * n):
                continue
            if best is None or max(sizes) < best:
                best, best_cuts = max(sizes), cuts
    return best_cuts


def split_acts(rows: list[dict]) -> list[Act]:
    """rows in time order -> acts in time order."""
    if not rows:
        return []
    if len(rows) < 3 * MIN_ACT_SHOTS:
        return [Act(1, month_span(rows), rows)]
    cuts = _season_cuts(rows) or [len(rows) // 3, 2 * len(rows) // 3]
    parts = [rows[:cuts[0]], rows[cuts[0]:cuts[1]], rows[cuts[1]:]]
    return [Act(n, month_span(part), part) for n, part in enumerate(parts, start=1)]


def allocate(total: int, sizes: list[int]) -> list[int]:
    """Split `total` picks across acts in proportion to their sizes (largest remainder)."""
    total = min(total, sum(sizes))
    if not sizes or total <= 0:
        return [0] * len(sizes)
    exact = [total * s / sum(sizes) for s in sizes]
    counts = [min(int(e), s) for e, s in zip(exact, sizes)]
    by_remainder = sorted(range(len(sizes)), key=lambda i: exact[i] - int(exact[i]), reverse=True)
    while sum(counts) < total:
        for i in by_remainder:
            if sum(counts) < total and counts[i] < sizes[i]:
                counts[i] += 1
    return counts


# 3. Scores


def components(row: dict, out_width: int, query_sims: dict | None) -> dict:
    long_side = max(row.get("width") or 0, row.get("height") or 0)
    parts = {
        "quality": float(row["quality"] or 0.0),
        "resolution": min(1.0, long_side / out_width),
        "video": 1.0 if row["media_type"] == "video" else 0.0,
    }
    if query_sims is not None:
        parts["query"] = float(query_sims.get(row["path"], 0.0))
    return parts


def base_score(parts: dict, weights: dict) -> float:
    return sum(weights[name] * value for name, value in parts.items())


# 4. Picking


def day_of(row: dict) -> str:
    return f"{row['captured_at']:%Y-%m-%d}"


def pick(act: Act, n: int, weights: dict, take: int, out_width: int,
         query_sims: dict | None) -> list[dict]:
    """Greedy picks for one act. Returns one explain entry per candidate."""
    rng = np.random.default_rng([take, act.number])
    entries = []
    for row in act.candidates:
        parts = components(row, out_width, query_sims)
        noise = 0.0 if take == 1 else float(rng.normal(scale=weights["take_noise"]))
        entries.append({"row": row, "components": parts, "base": base_score(parts, weights),
                        "noise": noise, "penalty": 0.0, "picked": False})
    per_theme: dict = {}
    per_day: dict = {}
    for _ in range(min(n, len(entries))):
        for e in entries:
            if not e["picked"]:
                e["penalty"] = (weights["theme_diversity"] * per_theme.get(e["row"]["theme"], 0)
                                + weights["same_day"] * per_day.get(day_of(e["row"]), 0))
        left = [e for e in entries if not e["picked"]]
        chosen = max(left, key=lambda e: (e["base"] + e["noise"] - e["penalty"], e["row"]["path"]))
        chosen["picked"] = True
        theme, day = chosen["row"]["theme"], day_of(chosen["row"])
        per_theme[theme] = per_theme.get(theme, 0) + 1
        per_day[day] = per_day.get(day, 0) + 1
    return entries


# 5. Order


def order_shots(rows: list[dict], how: str) -> list[dict]:
    by_time = sorted(rows, key=lambda r: (r["captured_at"], r["path"]))
    if how == "time":
        return by_time
    first_seen: dict = {}
    for n, row in enumerate(by_time):
        first_seen.setdefault(row["theme"], n)
    return sorted(by_time, key=lambda r: first_seen[r["theme"]])


def build(rows: list[dict], n_shots: int, weights: dict, take: int, out_width: int,
          min_video_s: float, query_sims: dict | None = None) -> Storyboard:
    pool = candidates(rows, min_video_s)
    if query_sims is not None:
        pool = [r for r in pool if r["path"] in query_sims]
    acts = split_acts(pool)
    counts = allocate(n_shots, [len(a.candidates) for a in acts])
    explain = []
    for act, count in zip(acts, counts):
        entries = pick(act, count, weights, take, out_width, query_sims)
        rng = np.random.default_rng([take, act.number, 1])
        act.order = "time" if take == 1 else ORDER_NAMES[int(rng.integers(len(ORDER_NAMES)))]
        act.shots = order_shots([e["row"] for e in entries if e["picked"]], act.order)
        position = {r["path"]: n for n, r in enumerate(act.shots, start=1)}
        for e in entries:
            row = e["row"]
            explain.append({
                "path": row["path"], "act": act.number, "media_type": row["media_type"],
                "captured_at": row["captured_at"].isoformat(), "theme": row["theme"],
                "components": {k: round(v, 4) for k, v in e["components"].items()},
                "base": round(e["base"], 4), "noise": round(e["noise"], 4),
                "penalty": round(e["penalty"], 4),
                "final": round(e["base"] + e["noise"] - e["penalty"], 4),
                "picked": e["picked"], "position": position.get(row["path"]),
            })
    return Storyboard(acts, explain)

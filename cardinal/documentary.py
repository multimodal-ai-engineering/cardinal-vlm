"""`cardinal documentary` and `cardinal trailer`. Read top to bottom.

1. Refresh moments and themes (as `cardinal cards` does: `cardinal include` may
   have changed what counts), and read the year's rows with their embeddings.
2. With --query, keep only the items the vector search finds (query.py).
3. Beat grid from --music, or the fixed tempo (beats.py).
4. Storyboard: acts, scored picks, order (storyboard.py). Deterministic per --take.
5. Captions for picked shots only, and a title per act (captions.py). Titles the
   user edited in `cardinal serve` replace the generated ones.
6. Timeline on the beat grid (timeline.py), then frames and encoding (film.py).
   The plain-text styles (deadpan, nature, sports, travel) add statistics cards
   (facts.py), and show lines over some shots and on chapter cards in their own
   voice (voices.py).
7. --explain writes every candidate's score components and pick status to a local
   JSON file and a TSV table next to the film.

Output goes to <data root>/out/film/. The run log (runs/film.jsonl) and the printed
summary hold options, counts and timings only: no paths, captions or places.
"""

import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from cardinal import (
    beats,
    captions,
    card_index,
    config,
    facts,
    film,
    looks,
    moments,
    paths,
    places,
    query,
    store,
    storyboard,
    styles,
    themes,
    timeline,
    voices,
)

FALLBACK_QUESTIONS = [
    "Which day of this year would you most like to live again?",
    "What did you photograph more than you expected?",
    "What is missing from these pictures?",
]


# ---------------------------------------------------------------------------
# Names and saved choices
# ---------------------------------------------------------------------------


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "query"


def film_name(kind: str, year: int, take: int, query_text: str | None) -> str:
    name = f"{year}-{kind}"
    if query_text:
        name += f"-{slug(query_text)}"
    if take != 1:
        name += f"-take{take}"
    return name


def film_title(year: int, query_text: str | None) -> str:
    if query_text:
        return f"{year}: {captions.sentence_case(query_text.strip())}"
    return f"{year}: A Documentary"


def titles_key(year: int, query_text: str | None) -> str:
    return f"{year}|{query_text.strip().lower()}" if query_text else str(year)


def chapters_file() -> Path:
    return paths.film_out_dir() / "chapters.json"


def read_title_edits() -> dict:
    path = chapters_file()
    return json.loads(path.read_text()) if path.exists() else {}


def save_title_edits(key: str, titles: dict[int, str]) -> None:
    """Store the user's chapter titles for one film key. Empty titles are removed."""
    edits = read_title_edits()
    edits[key] = {str(n): t.strip() for n, t in titles.items() if t and t.strip()}
    path = chapters_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(edits, indent=1) + "\n")
    tmp.replace(path)


def last_film_file() -> Path:
    return paths.film_out_dir() / "last.json"


def read_last_film() -> dict | None:
    path = last_film_file()
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def refresh_index(embedder) -> None:
    for uri in store.year_tables():
        moments.write_moments(uri)
    themes.run_themes(store.year_tables(), embedder)


def read_rows(year: int) -> list[dict]:
    import lance

    return lance.dataset(str(paths.year_table(year))).to_table().to_pylist()


def reflection_questions(index) -> list[str]:
    from cardinal.cards import reflection

    data = reflection.card(index)
    if not data or "skip" in data:
        return FALLBACK_QUESTIONS
    return data["lines"][:3]


def shot_image(shot: dict):
    """A small still of a shot, for a captioner that looks at pixels."""
    from cardinal import media

    if shot["media_type"] == "video":
        frame = media.video_middle_frame(Path(shot["path"]), shot.get("duration_s"))
        frame.thumbnail((672, 672))
        return frame
    return film.load_still(shot["path"], (672, 672))


def add_captions(board, captioner, title_edits: dict) -> None:
    """Caption each picked shot; title each act. Edited titles win."""
    needs_pixels = isinstance(captioner, captions.TrackBCaptioner)
    for act in board.acts:
        lines = []
        for shot in act.shots:
            image = shot_image(shot) if needs_pixels else None
            shot["caption"] = captioner.caption(shot, image)
            lines.append(shot["caption"])
        act.title = title_edits.get(str(act.number)) or captioner.chapter_title(act.shots, lines)


def act_facts(index, board, style: str) -> list[str | None]:
    """A statistics line or None per act, in the style's wording (facts.style_facts)."""
    themes_by_act = []
    for act in board.acts:
        counts = Counter(s["theme"] for s in act.shots if s.get("theme"))
        themes_by_act.append(counts.most_common(1)[0][0] if counts else None)
    return facts.style_facts(style, index, themes_by_act)


def set_shot_text(segments: list, style: styles.Style, take: int, acts: list = (),
                  places_enabled: bool = False) -> None:
    """Each shot's caption and, for a plain-text style, its lines in the style's voice.

    A plain-text style shows lines on one shot in `style.text_every`. With
    `skip_repeats` (travel), a line shows only when it differs from the last one
    shown, so "Day 3. Lisbon." appears when the day or the city changes.
    """
    act_of = {shot["path"]: act for act in acts for shot in act.shots}
    shown = None
    shots = [s for s in segments if s.kind == "shot"]
    for position, segment in enumerate(shots):
        caption = segment.shot.get("caption", "")
        segment.text["caption"] = caption
        if not style.plain_text:
            continue
        voice = voices.SHOT_LINES[style.name]
        lines = voice(segment.shot, caption, act_of.get(segment.shot.get("path")), places_enabled)
        if not timeline.shows_text(take, position, style.text_every):
            lines = []
        if style.skip_repeats and lines == shown:
            lines = []
        if lines:
            shown = lines
        segment.text["lines"] = lines


def set_chapter_lines(segments: list, style: styles.Style, acts: list,
                      places_enabled: bool = False) -> None:
    """A plain-text style's chapter card line, such as "Late summer." or "Round 2. Dinners."."""
    chapter_line = voices.CHAPTER_LINES.get(style.name)
    if chapter_line is None:
        return
    act_by_number = {act.number: act for act in acts}
    for segment in segments:
        if segment.kind == "chapter":
            segment.text["line"] = chapter_line(act_by_number[segment.text["part"]],
                                                places_enabled)


def add_cities(shots: list[dict]) -> None:
    located = [s for s in shots if s.get("gps_lat") is not None]
    for shot, city in zip(located, places.nearest_cities(
            [(s["gps_lat"], s["gps_lon"]) for s in located])):
        shot["city"] = city


def write_explain(entries: list[dict], base: Path) -> list[Path]:
    """The candidate table, as JSON and as TSV. Local files; they hold paths."""
    json_path = base.with_suffix(".explain.json")
    json_path.write_text(json.dumps(entries, indent=1) + "\n")
    names = sorted({k for e in entries for k in e["components"]})
    header = ["picked", "act", "position", "final", "base", "noise", "penalty",
              *names, "theme", "media_type", "captured_at", "path"]
    rows = ["\t".join(header)]
    for e in sorted(entries, key=lambda e: (e["act"], not e["picked"], -e["final"])):
        values = [e["picked"], e["act"], e["position"] or "", e["final"], e["base"], e["noise"],
                  e["penalty"], *[e["components"].get(n, "") for n in names], e["theme"] or "",
                  e["media_type"], e["captured_at"], e["path"]]
        rows.append("\t".join(str(v) for v in values))
    tsv_path = base.with_suffix(".explain.tsv")
    tsv_path.write_text("\n".join(rows) + "\n")
    return [json_path, tsv_path]


def record_stats(stats: dict) -> None:
    run_dir = paths.runs_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    entry = {"at": datetime.now().isoformat(timespec="seconds"), **stats}
    with open(run_dir / "film.jsonl", "a") as handle:
        handle.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------


def run_film(kind: str = "documentary", year: int | None = None, style: str = "documentary",
             take: int = 1, music: Path | None = None, letterbox: bool = False,
             places_enabled: bool = False, query_text: str | None = None,
             explain: bool = False, embedder=None, out=None) -> dict:
    out = out or sys.stdout
    if style not in styles.STYLES:
        raise ValueError(f"unknown style {style!r}; choose from {', '.join(styles.STYLES)}")
    if take < 1:
        raise ValueError("--take starts at 1")
    cfg = config.load()["film"]
    started = time.perf_counter()

    # 1. Index
    embedder = embedder or themes.load_embedder()
    refresh_index(embedder)
    index = card_index.load(year, places_enabled)
    year = index.year
    rows = read_rows(year)
    prepared = time.perf_counter()

    # 2-4. Search, beats, storyboard
    query_sims = None
    if query_text:
        query_emb = embedder.embed_texts([query.query_prompt(query_text)])[0]
        q = cfg["query"]
        query_sims = query.search(paths.year_table(year), query_emb, q["top_k"], q["margin"],
                                  q["index_min_rows"], text=query_text)
    look_style = styles.STYLES[style]
    doc_grid = beats.beat_grid(music, cfg["documentary_seconds"], cfg["fixed_bpm"])
    shot_seconds = doc_grid.beats_for(look_style.shot_seconds) * doc_grid.interval
    stat_cards = facts.MAX_STAT_CARDS if look_style.stat_cards and kind == "documentary" else 0
    planned = timeline.plan_shot_count(cfg["documentary_seconds"], shot_seconds,
                                       stat_cards=stat_cards)
    board = storyboard.build(rows, planned, cfg["score"], take, cfg["width"], cfg["min_video_s"],
                             query_sims)
    if not board.shots():
        raise SystemExit("Nothing to put in the film" + (" for that query." if query_text
                                                         else ". Index some photos first."))
    selected = time.perf_counter()

    # 5. Captions, titles, places
    labels = themes.load_labels()
    captioner = captions.load_captioner(embedder, labels)
    key = titles_key(year, query_text)
    add_captions(board, captioner, read_title_edits().get(key, {}))
    if places_enabled:
        add_cities(board.shots())
    captioned = time.perf_counter()

    # 6. Timeline and render
    title = film_title(year, query_text)
    if kind == "documentary":
        grid = doc_grid
        stat_lines = act_facts(index, board, style) if look_style.stat_cards else None
        questions = [] if look_style.end_line else reflection_questions(index)
        segments = timeline.documentary(board, grid, title, questions, shot_seconds, planned,
                                        cfg["max_video_s"], take, still=look_style.still,
                                        facts=stat_lines, end_line=look_style.end_line,
                                        moves=look_style.moves)
    else:
        grid = beats.beat_grid(music, cfg["trailer_seconds"], cfg["fixed_bpm"])
        fast = grid.beats_for(look_style.shot_seconds * styles.TRAILER_SPEEDUP) * grid.interval
        segments = timeline.trailer(board, board.explain, grid, title, cfg["trailer_seconds"],
                                    fast, cfg["max_video_s"], take, still=look_style.still,
                                    moves=look_style.moves)
    set_shot_text(segments, look_style, take, board.acts, places_enabled)
    set_chapter_lines(segments, look_style, board.acts, places_enabled)
    folder = paths.film_out_dir()
    name = film_name(kind, year, take, query_text)
    target = folder / f"{name}.mp4"
    settings = film.FilmSettings(
        cfg["width"], cfg["height"], cfg["fps"], look_style, looks.LOOKS[style], letterbox,
        # The trailer drops lower-thirds; plain-text styles keep their lines in it too.
        text_over_shots=kind == "documentary" or look_style.plain_text,
        cube_path=folder / f"look-{style}.cube")
    rendered = film.render_film(segments, settings, target, music, grid.music_seconds)
    finished = time.perf_counter()

    explain_files = write_explain(board.explain, folder / name) if explain else []
    shots = [s.shot for s in segments if s.kind == "shot"]
    options = {"kind": kind, "year": year, "style": style, "take": take,
               "music": str(music) if music else None, "letterbox": letterbox,
               "places": places_enabled, "query": query_text}
    last = {**options, "file": target.name, "title_key": key,
            "chapters": [{"part": a.number, "span": a.span, "title": a.title}
                         for a in board.acts]}
    if kind == "documentary":
        last_film_file().write_text(json.dumps(last, indent=1) + "\n")

    stats = {
        "command": kind, "style": style, "take": take, "music": music is not None,
        "beat_source": grid.source, "letterbox": letterbox, "places": places_enabled,
        "query": query_text is not None, "captioner": captioner.name,
        "candidates": len(board.explain), "acts": len(board.acts),
        "shots": len(shots), "stat_cards": sum(s.kind == "stat" for s in segments),
        "photos": sum(s["media_type"] != "video" for s in shots),
        "videos": sum(s["media_type"] == "video" for s in shots),
        "frames": rendered["frames"], "film_seconds": rendered["seconds"],
        "size": f"{cfg['width']}x{cfg['height']}@{cfg['fps']}",
        "seconds": {
            "index_refresh_and_model": round(prepared - started, 2),
            "select": round(selected - prepared, 2),
            "captions": round(captioned - selected, 2),
            "render_and_encode": round(finished - captioned, 2),
            "total": round(time.perf_counter() - started, 2),
        },
    }
    record_stats(stats)
    print(f"{title} ({kind}, {style}, take {take}): {stats['shots']} shots"
          f" ({stats['photos']} photos, {stats['videos']} videos) from {stats['candidates']}"
          f" candidates in {stats['acts']} act(s), {rendered['seconds']} s of film,"
          f" rendered in {stats['seconds']['total']} s", file=out)
    print(f"  captions: {captioner.name}; cuts: {grid.source} beat grid", file=out)
    print(f"  wrote {target}", file=out)
    for path in explain_files:
        print(f"  explain: {path}", file=out)
    return {**stats, "file": str(target), "explain_files": [str(p) for p in explain_files],
            "chapters": last["chapters"]}

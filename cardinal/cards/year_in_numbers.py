"""Card 1: the year in numbers.

Photos are counted after duplicates are removed. Moments count bursts of similar
shots once (see cardinal/moments.py).
"""

ORDER = 10


def card(index):
    photos = index.photos()
    videos = index.videos()
    if not photos and not videos:
        return {"skip": "no included photos or videos"}
    seconds = sum(v["duration_s"] or 0.0 for v in videos)
    unknown_length = sum(v["duration_s"] is None for v in videos)
    days = {r["captured_at"].date() for r in index.dated(index.items())}
    moments = index.moments(index.items())
    exact = len(index.duplicates(kind="exact_sha256"))
    near = len(index.duplicates(kind="near_phash"))
    lines = [
        f"{len(photos):,} photos",
        f"{len(moments):,} moments",
        f"{len(videos):,} videos",
        f"{seconds / 3600:.1f} hours of video",
        f"{len(days)} days with at least one photo or video",
    ]
    note = (f"Duplicates are not counted ({exact} exact copies, {near} near copies)."
            " A moment is a burst of similar shots and counts once."
            " Screenshots and documents are left out."
            " Days use capture times from photo metadata only.")
    if unknown_length:
        note += f" Video still frames with no known length: {unknown_length}."
    return {"title": f"{index.year} in numbers", "headline": f"{len(photos) + len(videos):,}",
            "lines": lines, "note": note}

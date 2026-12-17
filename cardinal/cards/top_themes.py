"""Card 3: the themes you photographed most."""

ORDER = 30
TOP = 5


def card(index):
    counts = index.theme_counts()
    if not counts:
        return {"skip": "no themes in the index"}
    top = counts.most_common(TOP)
    name, count = top[0]
    best = index.best_of(index.in_theme({name}))
    return {
        "title": "What you photographed",
        "headline": f"You photographed {name} {count:,} times",
        "lines": [f"{n}: {c:,}" for n, c in top[1:]],
        "images": [{"path": best["path"], "caption": ""}] if best else [],
        "note": ("Counted in moments: a burst of similar shots counts once. Themes come from"
                 " grouping similar photos and naming each group from a fixed list of scenes"
                 " and activities. Names can be wrong."),
    }

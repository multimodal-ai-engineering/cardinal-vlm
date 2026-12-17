"""Synthetic charts and tables with exact values, for v0.3 stage 3. Read top to bottom.

The v0.2 models read chart and table values badly (ChartQA 11.4%) and invent
near-miss digits. Public chart data either has no exact values or comes with
license questions. Here every chart is drawn with matplotlib from values we
chose, so every number on it is known, and each question asks for one of
them or for a fact computed from them.

    seed -> Chart: family, categories, one or more series of values, labels on or off
         -> questions: value lookups, max / min, differences, sums, counts
         -> matplotlib (Agg) at the chart's pixel size -> PNG bytes

Families: bar, hbar, line, pie and table for training; grouped_bar and
lollipop only in the held-out eval set (configs/pipeline_v03_charts.yaml),
to test reading on chart styles never trained on.

Exact values. A chart either prints its values (data labels, a table, pie
percentages) or does not. When it does, every question has one exact answer.
When it does not, the values sit on multiples of half the axis tick step and
gridlines are drawn, so a value can still be read exactly from the axis: an
"axis" question. Eval (eval/track_b_eval.py, task synth_charts) scores every
question by exact match and by relaxed match (numbers within 5%).

Turns, in the stage-table row format ([question, answer, group]):
group `chart`, 4-6 questions per chart, in random order. A table also gets
"Transcribe this table as Markdown." when it has at most 40 cells.

Determinism. Everything random comes from `random.Random(f"synth_charts/{seed}")`;
matplotlib's Agg renderer draws the same pixels for the same version (pinned
in uv.lock) and font files (sha256-pinned in the config).

Values and names are made up (pipeline/synth_values.py word lists and the
lists below); no third-party data. License: see LICENSES.md.
"""

import io
import json
import math
import random
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from pipeline import synth_values as v

TRAIN_FAMILIES = ["bar", "hbar", "line", "pie", "table"]
HELDOUT_FAMILIES = ["grouped_bar", "lollipop"]
TRANSCRIBE_TABLE = "Transcribe this table as Markdown."
MAX_TRANSCRIBED_CELLS = 40

# ---------------------------------------------------------------------------
# 1. What a chart shows
# ---------------------------------------------------------------------------

REGION_NAMES = ["North", "South", "East", "West", "Central", "Coastal", "Highland", "Valley",
                "Lakeside", "Harbor", "Prairie", "Riverside"]  # fmt: skip
TEAM_NAMES = ["Falcons", "Otters", "Comets", "Maples", "Pioneers", "Rovers", "Herons",
              "Lynx", "Tides", "Summit", "Badgers", "Larks"]  # fmt: skip
SHORT_MONTHS = [m[:3] for m in v.MONTHS]

# (measure, unit shown on the axis, decimals the values use)
MEASURES = [
    ("Revenue", "million USD", 1),
    ("Units sold", "thousands", 0),
    ("Visitors", "thousands", 1),
    ("Rainfall", "mm", 0),
    ("Average price", "USD", 2),
    ("Output", "tonnes", 0),
    ("Score", "points", 1),
    ("Orders", "count", 0),
    ("Energy use", "MWh", 1),
    ("Wait time", "minutes", 1),
]


@dataclass
class Chart:
    family: str
    title: str
    noun: str  # what a category is: "month", "region", "team", "store", "year"
    categories: list[str]
    series: list[tuple[str, list[float]]]  # (name, one value per category)
    measure: str
    unit: str
    decimals: int
    labeled: bool  # values printed on the chart
    tick_step: float  # axis tick spacing (unlabeled charts sit on half steps)


def category_set(rng: random.Random, n: int) -> tuple[str, list[str]]:
    kind = rng.choice(["month", "year", "region", "team", "store", "product"])
    if kind == "month":
        start = rng.randrange(12 - n + 1)
        return "month", SHORT_MONTHS[start : start + n]
    if kind == "year":
        start = rng.randint(2008, 2027 - n)
        return "year", [str(y) for y in range(start, start + n)]
    if kind == "region":
        return "region", rng.sample(REGION_NAMES, n)
    if kind == "team":
        return "team", rng.sample(TEAM_NAMES, n)
    if kind == "store":
        names: list[str] = []
        while len(names) < n:
            name = rng.choice(v.COMPANY_FIRST)
            if name not in names:
                names.append(name)
        return "store", names
    return "product", rng.sample(v.GOODS, n)


def distinct_values(rng: random.Random, n: int, top: float, decimals: int, step: float | None):
    """n different values between 8% and 100% of `top`. With `step`, each is a
    multiple of step / 2, so it can be read exactly from a gridded axis."""
    values: list[float] = []
    while len(values) < n:
        x = rng.uniform(0.08, 1.0) * top
        if step:
            x = round(x / (step / 2)) * (step / 2)
        x = round(x, decimals)
        if x > 0 and x not in values:
            values.append(x)
    return values


def nice_step(top: float) -> float:
    """A tick step that gives ~4-8 ticks up to `top`: 1, 2 or 5 times a power of 10."""
    raw = top / 6
    power = 10 ** math.floor(math.log10(raw))
    return next(k * power for k in (1, 2, 5, 10) if raw <= k * power)


def decimals_of(x: float) -> int:
    """Digits after the point that x needs: 2.5 -> 1, 0.05 -> 2, 50 -> 0."""
    return max(0, -Decimal(str(x)).normalize().as_tuple().exponent)


def pie_shares(rng: random.Random, n: int) -> list[float]:
    """n different whole percentages that sum to 100, each at least 3."""
    while True:
        cuts = sorted(rng.sample(range(3, 98), n - 1))
        shares = [b - a for a, b in zip([0, *cuts], [*cuts, 100], strict=True)]
        if min(shares) >= 3 and len(set(shares)) == n:
            return [float(x) for x in shares]


def make_chart(seed: int, family: str) -> Chart:
    rng = random.Random(f"synth_charts/{seed}")
    n = rng.randint(3, 6) if family == "pie" else rng.randint(3, 8)
    noun, categories = category_set(rng, n)
    measure, unit, decimals = rng.choice(MEASURES)
    labeled = family in ("pie", "table") or rng.random() < 0.6
    n_series = {"grouped_bar": rng.randint(2, 3), "table": rng.randint(1, 4)}.get(family, 1)
    if family == "line":
        n_series = rng.choice([1, 1, 2])
    top = 10 ** rng.randint(1, 3) * rng.choice([1, 2, 5])
    step = nice_step(top)
    if not labeled:
        # Values on half steps of the axis: as many decimals as half a step has.
        decimals = decimals_of(step / 2)
    names = [str(2020 + i) for i in range(n_series)] if noun != "year" else ["A", "B", "C", "D"]
    if n_series == 1:
        names = [measure]
    series = [(names[i], distinct_values(rng, n, top, decimals, None if labeled else step))
              for i in range(n_series)]  # fmt: skip
    if family == "pie":
        series, measure, unit, decimals = [("Share", pie_shares(rng, n))], "Share", "%", 0
    title = f"{measure} by {noun}" + (f" ({unit})" if unit and unit != "%" else "")
    return Chart(family, title, noun, categories, series, measure, unit, decimals, labeled, step)


# ---------------------------------------------------------------------------
# 2. Questions with exact answers
# ---------------------------------------------------------------------------


def fmt(x: float, decimals: int) -> str:
    return f"{x:.{decimals}f}"


def questions(chart: Chart, rng: random.Random) -> list[list[str]]:
    """[question, answer, kind]: kinds value, axis, max, min, diff, sum, count, compare.
    `axis` is a value read from the axis of an unlabeled chart."""
    out = []
    name, values = chart.series[0]
    cats, d = chart.categories, chart.decimals
    multi = len(chart.series) > 1
    for_series = f" for {name}" if multi else ""
    value_kind = "value" if chart.labeled else "axis"

    for i in rng.sample(range(len(cats)), min(2, len(cats))):
        out.append([f"What value does the chart show for {cats[i]}{for_series}?",
                    fmt(values[i], d), value_kind])  # fmt: skip
    hi, lo = values.index(max(values)), values.index(min(values))
    out.append([f"Which {chart.noun} has the highest {chart.measure.lower()}{for_series}?",
                cats[hi], "max"])  # fmt: skip
    out.append([f"Which {chart.noun} has the lowest {chart.measure.lower()}{for_series}?",
                cats[lo], "min"])  # fmt: skip
    a, b = rng.sample(range(len(cats)), 2)
    diff_q = f"What is the difference in {chart.measure.lower()} between {cats[a]} and {cats[b]}"
    out.append([f"{diff_q}{for_series}?", fmt(abs(values[a] - values[b]), d), "diff"])
    if chart.labeled and chart.family != "pie":
        out.append([f"What is the total {chart.measure.lower()} of all {chart.noun}s{for_series}?",
                    fmt(sum(values), d), "sum"])  # fmt: skip
    out.append([f"How many {chart.noun}s are shown?", str(len(cats)), "count"])
    if multi:
        other, other_values = chart.series[1]
        i = rng.randrange(len(cats))
        larger = name if values[i] > other_values[i] else other
        if values[i] != other_values[i]:
            out.append([f"For {cats[i]}, which is higher: {name} or {other}?", larger, "compare"])
    rng.shuffle(out)
    return out[: rng.randint(4, 6)]


def markdown(chart: Chart) -> str:
    header = [chart.noun.capitalize()] + [name for name, _ in chart.series]
    rows = [[c] + [fmt(vals[i], chart.decimals) for _, vals in chart.series]
            for i, c in enumerate(chart.categories)]  # fmt: skip
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def chart_turns(chart: Chart, rng: random.Random) -> list[list[str]]:
    """Training turns: the questions (group `chart`), plus the Markdown of a small table."""
    turns = [[q, a, "chart"] for q, a, _ in questions(chart, rng)]
    cells = len(chart.categories) * (len(chart.series) + 1)
    if chart.family == "table" and cells <= MAX_TRANSCRIBED_CELLS:
        turns.append([TRANSCRIBE_TABLE, markdown(chart), "chart"])
    return turns


# ---------------------------------------------------------------------------
# 3. Drawing (matplotlib, Agg)
# ---------------------------------------------------------------------------


def figure_size(rng: random.Random, family: str) -> tuple[int, int]:
    """Pixel size: 900-1600 wide; an hbar may be taller than wide. (render sets a
    table's height from its rows.)"""
    width = rng.randrange(900, 1601, 4)
    ratio = rng.uniform(0.9, 1.4) if family == "hbar" else rng.uniform(0.55, 0.8)
    return width, int(width * ratio)


def draw_bars(ax, chart: Chart, horizontal: bool, lollipop: bool = False) -> None:
    cats, d = chart.categories, chart.decimals
    k = len(chart.series)
    width = 0.8 / k
    for j, (name, vals) in enumerate(chart.series):
        pos = [i + (j - (k - 1) / 2) * width for i in range(len(cats))]
        if lollipop:
            ax.vlines(pos, 0, vals, linewidth=2)
            ax.plot(pos, vals, "o", markersize=9, label=name)
            bars = None
        elif horizontal:
            bars = ax.barh(pos, vals, height=width * 0.9, label=name)
        else:
            bars = ax.bar(pos, vals, width=width * 0.9, label=name)
        if chart.labeled:
            if bars is not None:
                ax.bar_label(bars, labels=[fmt(x, d) for x in vals], padding=3)
            else:
                for x, y in zip(pos, vals, strict=True):
                    ax.annotate(fmt(y, d), (x, y), textcoords="offset points", xytext=(0, 8),
                                ha="center")  # fmt: skip
    ticks = list(range(len(cats)))
    if horizontal:
        ax.set_yticks(ticks, cats)
        ax.invert_yaxis()  # first category on top, as read
    else:
        ax.set_xticks(ticks, cats)
        tilt_long_labels(ax, cats)


def tilt_long_labels(ax, cats: list[str]) -> None:
    """Long names under many bars would overlap: tilt them, as chart tools do."""
    if len(cats) > 4 and max(len(c) for c in cats) > 8:
        ax.tick_params(axis="x", labelrotation=30)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")


def draw_line(ax, chart: Chart) -> None:
    x = list(range(len(chart.categories)))
    for name, vals in chart.series:
        ax.plot(x, vals, marker="o", linewidth=2, label=name)
        if chart.labeled:
            for xi, y in zip(x, vals, strict=True):
                ax.annotate(fmt(y, chart.decimals), (xi, y), textcoords="offset points",
                            xytext=(0, 8), ha="center")  # fmt: skip
    ax.set_xticks(x, chart.categories)
    tilt_long_labels(ax, chart.categories)


def draw_pie(ax, chart: Chart) -> None:
    vals = chart.series[0][1]
    labels = [f"{c} {fmt(x, chart.decimals)}%" for c, x in zip(chart.categories, vals, strict=True)]
    ax.pie(vals, labels=labels, startangle=90, counterclock=False)
    ax.axis("equal")


def draw_table(ax, chart: Chart, font_size: float) -> None:
    header = [chart.noun.capitalize()] + [name for name, _ in chart.series]
    rows = [[c] + [fmt(vals[i], chart.decimals) for _, vals in chart.series]
            for i, c in enumerate(chart.categories)]  # fmt: skip
    ax.axis("off")
    # bbox [0, 0, 1, 1]: the table fills the axes, so the figure height sets the row height.
    table = ax.table(cellText=rows, colLabels=header, bbox=[0, 0, 1, 1], cellLoc="right")
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)


def axis_style(ax, chart: Chart) -> None:
    """Gridlines on every tick, so an unlabeled value on a half step can be read."""
    from matplotlib.ticker import MultipleLocator

    horizontal = chart.family == "hbar"
    axis = ax.xaxis if horizontal else ax.yaxis
    axis.set_major_locator(MultipleLocator(chart.tick_step))
    ax.grid(axis="x" if horizontal else "y", linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)
    label = f"{chart.measure} ({chart.unit})" if chart.unit else chart.measure
    (ax.set_xlabel if horizontal else ax.set_ylabel)(label)


def render(chart: Chart, rng: random.Random, font_file: str | None) -> tuple[bytes, dict]:
    """PNG bytes of the chart and how it was drawn."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib import pyplot as plt

    width, height = figure_size(rng, chart.family)
    font_size = rng.uniform(11, 16)
    if chart.family == "table":  # rows ~2.4 x the font's pixel size, plus room for the title
        font_px = font_size * 100 / 72
        height = round((len(chart.categories) + 1) * font_px * rng.uniform(2.0, 2.8) + 5 * font_px)
    rc = {"font.size": font_size, "axes.titlesize": font_size * 1.25}
    if font_file:
        font_manager.fontManager.addfont(font_file)
        rc["font.family"] = font_manager.FontProperties(fname=font_file).get_name()
    style = rng.choice(["default", "seaborn-v0_8-whitegrid", "ggplot", "bmh"])
    with plt.style.context(style), plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
        if chart.family in ("bar", "hbar", "grouped_bar", "lollipop"):
            draw_bars(ax, chart, chart.family == "hbar", chart.family == "lollipop")
            axis_style(ax, chart)
        elif chart.family == "line":
            draw_line(ax, chart)
            axis_style(ax, chart)
        elif chart.family == "pie":
            draw_pie(ax, chart)
        else:
            draw_table(ax, chart, font_size)
        if len(chart.series) > 1 and chart.family != "table":
            ax.legend()
        ax.set_title(chart.title)
        fig.tight_layout()
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=100, metadata={"Software": None})
        plt.close(fig)
    font = Path(font_file).name if font_file else "matplotlib default"
    look = {"font": font, "font_size": round(font_size, 1), "style": style}
    return buffer.getvalue(), look


# ---------------------------------------------------------------------------
# 4. One chart, a chunk of charts, the held-out eval set
# ---------------------------------------------------------------------------


def family_of(seed: int, families: list[str]) -> str:
    return families[seed % len(families)]


def render_chart(seed: int, family: str, font_files: list[str]) -> tuple[bytes, dict]:
    """(PNG bytes, record) for one seed. The record holds the values and turns."""
    chart = make_chart(seed, family)
    rng = random.Random(f"synth_charts/{seed}/draw")
    font = rng.choice(font_files) if font_files else None
    data, look = render(chart, rng, font)
    record = {
        "seed": seed,
        "family": family,
        "labeled": chart.labeled,
        "categories": chart.categories,
        "series": chart.series,
        "decimals": chart.decimals,
        "turns": chart_turns(chart, random.Random(f"synth_charts/{seed}/turns")),
        **look,
    }
    return data, record


def font_files(scfg: dict) -> list[str]:
    return [str(Path(scfg["font_dir"]) / f["file"]) for f in scfg["fonts"]]


def build_chunk(cfg: dict, chunk: int, render_one=None) -> dict:
    """Charts `chunk * chunk_charts` .. +chunk_charts: image shards and one catalog
    part, the shapes synth_pages.build_chunk writes, so ingest reads them unchanged.
    `render_one(seed, family, fonts)` draws one chart (default: render_chart here;
    v0.3.2 passes synth_charts_wide.render_chart)."""
    from pipeline.catalog import write_catalog
    from pipeline.fetch import shard_record, write_shard

    render_one = render_one or render_chart
    start_time = time.time()
    scfg, ccfg = cfg["synth"], cfg["catalog"]
    fonts = font_files(scfg)
    first = scfg["seed_start"] + chunk * scfg["chunk_charts"]
    seeds = range(first, min(first + scfg["chunk_charts"], scfg["seed_start"] + scfg["charts"]))
    name = scfg["source"]
    rows, records, shard_paths, counts = [], [], [], {}

    def flush():
        path = f"{ccfg['build_shards_dir']}/{name}/{chunk:04d}_{len(shard_paths):03d}.parquet"
        write_shard(records, Path(path))
        for row in rows[len(rows) - len(records) :]:
            row["image_shard"] = path
        shard_paths.append(path)
        records.clear()

    for seed in seeds:
        family = family_of(seed, scfg["families"])
        data, chart = render_one(seed, family, fonts)
        key = f"{name}/{family}/{seed:07d}"
        records.append(shard_record(key, data, ccfg["max_side"], ccfg["jpeg_quality"],
                                    ccfg.get("max_pixels")))  # fmt: skip
        rows.append({"id": key, "source": name, "source_id": seed, "text": None, "captions": [],
                     "qa": json.dumps(chart["turns"]), "license": scfg["license"],
                     "license_url": None, "url": f"synthetic://{name}/{seed}",
                     "image_key": key})  # fmt: skip
        counts[f"family/{family}"] = counts.get(f"family/{family}", 0) + 1
        counts["labeled"] = counts.get("labeled", 0) + chart["labeled"]
        counts["turns"] = counts.get("turns", 0) + len(chart["turns"])
        for kind in chart.get("kinds", []):  # question kinds, when the renderer reports them
            counts[f"kind/{kind}"] = counts.get(f"kind/{kind}", 0) + 1
        if len(records) == ccfg["shard_size"]:
            flush()
    if records:
        flush()
    write_catalog(rows, f"{ccfg['build_dir']}/parts/{name}_{chunk:04d}.parquet")
    return {"chunk": chunk, "charts": len(rows), "first_seed": first, **counts,
            "shards": len(shard_paths), "seconds": round(time.time() - start_time, 1)}  # fmt: skip


def build_heldout(cfg: dict) -> list[dict]:
    """The held-out eval charts: their own seed range; half from HELDOUT_FAMILIES,
    never trained on, half from the training families. Every question is kept,
    with its kind (eval/track_b_eval.py:synth_charts scores by kind)."""
    from pipeline.common import normalize_image

    hcfg, scfg, ccfg = cfg["synth"]["heldout"], cfg["synth"], cfg["catalog"]
    fonts = font_files(scfg)
    rows = []
    for seed in range(hcfg["seed_start"], hcfg["seed_start"] + hcfg["charts"]):
        pool = hcfg["heldout_families"] if seed % 2 else scfg["families"]
        family = family_of(seed // 2, pool)
        data, record = render_chart(seed, family, fonts)
        stored, width, height = normalize_image(data, ccfg["max_side"], ccfg["jpeg_quality"],
                                                ccfg.get("max_pixels"))  # fmt: skip
        qa = questions(make_chart(seed, family), random.Random(f"synth_charts/heldout/{seed}"))
        rows.append({"id": f"synth_charts_heldout/{family}/{seed}", "seed": seed, "family": family,
                     "unseen_family": family in hcfg["heldout_families"],
                     "labeled": record["labeled"], "image": stored, "width": width,
                     "height": height, "qa": json.dumps(qa)})  # fmt: skip
    return rows

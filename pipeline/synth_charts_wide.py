"""Wider synthetic charts for v0.3.2 stage 3: web-chart layouts. Read top to bottom.

v0.3.1 reads ChartQA charts badly (16.8 relaxed), even on plain lookups.
ChartQA charts are web charts: value labels printed on bars, horizontal bars
with long category names, pies and donuts with percentages, stacked and
grouped bars, line charts with markers and a few annotated points, a title
block with a subtitle and a source line, legends in different places, and
many fonts, colors and backgrounds. pipeline/synth_charts.py (v0.3) draws a
narrower set: one title, matplotlib style sheets, no stacking, no donuts, no
footers. This module draws the wider set; synth_charts.py stays unchanged so
the held-out `synth_charts` eval set (its seeds and drawing) does not move.

    seed -> WideChart: kind, categories, series of values, measure, colors, labeled or not
         -> questions: lookup, extremes, comparisons, computed (ChartQA-style)
         -> matplotlib (Agg) with a randomly chosen layout -> PNG bytes

Kinds: bar, hbar, line, grouped_bar, stacked_bar, stacked_hbar (each row is
100%), pie and donut. Lollipop charts stay out, so the held-out eval set keeps
one chart kind never trained on.

Exact answers. A labeled chart prints every value it is asked about. An
unlabeled chart has gridlines on every tick and its values sit on multiples
of half the tick step, as in v0.3. A question about an unlabeled chart is
kept only if a reader who misreads each value by a tenth of a tick step still
lands within ChartQA's relaxed tolerance (5%, eval/track_b_eval.py
relaxed_match). Answers are bare numbers without units, trailing zeros or
thousands separators ("12.5", "1340"), category names, "Yes"/"No",
"Increase"/"Decrease" or a color name, as ChartQA labels are.

Turns: [question, answer, "chart"], 5-7 per chart. The record also keeps each
question's kind for build statistics.

Determinism: everything random comes from `random.Random(f"synth_charts_wide/{seed}...")`;
matplotlib is pinned in uv.lock and the fonts are sha256-pinned in the config.

Values and names are made up; no third-party data. License: LICENSES.md.
"""

import io
import logging
import math
import random
import textwrap
import warnings
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from pipeline import synth_charts as sc
from pipeline import synth_values as v

NAMESPACE = "synth_charts_wide"
KINDS = ["bar", "hbar", "line", "grouped_bar", "stacked_bar", "stacked_hbar", "pie", "donut"]

# ---------------------------------------------------------------------------
# 1. What a chart shows
# ---------------------------------------------------------------------------

COUNTRIES = ["Canada", "Mexico", "Brazil", "Chile", "Argentina", "France", "Germany", "Italy",
             "Spain", "Poland", "Sweden", "Norway", "Greece", "Egypt", "Kenya", "Nigeria",
             "India", "Japan", "Vietnam", "Indonesia", "Australia", "New Zealand",
             "South Africa", "Peru"]  # fmt: skip
AGE_GROUPS = ["18-29", "30-49", "50-64", "65+"]
GROUPS = ["Men", "Women", "Urban", "Rural", "Ages 18-29", "Ages 65+", "College graduates",
          "No college degree", "Full-time workers", "Retired", "Students", "Parents"]  # fmt: skip
# Long names, as horizontal bar charts in reports and news articles have.
LONG_LABELS = {
    "activity": ["Reading books for pleasure", "Watching videos online", "Cooking at home",
                 "Walking or hiking", "Playing video games", "Listening to podcasts",
                 "Gardening", "Visiting museums", "Volunteering in the community",
                 "Doing crafts or hobbies", "Exercising at a gym", "Attending live music"],
    "sector": ["Health care and social assistance", "Retail trade", "Construction",
               "Manufacturing", "Education services", "Accommodation and food services",
               "Transportation and warehousing", "Finance and insurance",
               "Professional and technical services", "Agriculture, forestry and fishing",
               "Information and media", "Public administration"],
    "reason": ["Cost of living is too high", "Not enough time", "Lack of public transport",
               "Prefer to stay at home", "Health concerns", "Too far away", "Not interested",
               "Could not find information", "Safety concerns", "Prices went up"],
    "channel": ["Online store", "Supermarket", "Local shop", "Market stall", "Phone order",
                "Mail order", "Wholesale club"],
}  # fmt: skip
# Answer scales for 100% stacked bars (survey results), in display order.
ANSWER_SCALES = [["Agree", "Neutral", "Disagree"],
                 ["Very satisfied", "Somewhat satisfied", "Not satisfied"],
                 ["Better", "About the same", "Worse"],
                 ["Often", "Sometimes", "Rarely", "Never"],
                 ["Strongly agree", "Agree", "Disagree", "Strongly disagree"]]  # fmt: skip
SERIES_PAIRS = [["Men", "Women"], ["Online", "In store"], ["Domestic", "Export"],
                ["Urban", "Rural"], ["Full-time", "Part-time"], ["Public", "Private"]]  # fmt: skip
TIME_NOUNS = ("year", "month")


@dataclass(frozen=True)
class Measure:
    name: str  # "Revenue"
    unit: str  # for the subtitle or axis title: "million USD", "%"
    prefix: str  # printed before a value: "$"
    suffix: str  # printed after a value: "%"
    decimals: int  # of a labeled value
    tops: tuple  # axis tops to choose from


MEASURES = [
    Measure("Share of respondents", "%", "", "%", 0, (50, 100)),
    Measure("Share of adults", "%", "", "%", 0, (40, 60, 100)),
    Measure("Unemployment rate", "%", "", "%", 1, (10, 20)),
    Measure("Growth rate", "%", "", "%", 1, (5, 10, 20)),
    Measure("Revenue", "million USD", "$", "", 1, (20, 50, 200, 500)),
    Measure("Sales", "billion USD", "$", "", 2, (2, 5, 10)),
    Measure("Average price", "USD", "$", "", 2, (10, 20, 50)),
    Measure("Number of visitors", "thousands", "", "", 0, (100, 500, 2000)),
    Measure("Units sold", "", "", "", 0, (1000, 5000, 20000, 50000)),
    Measure("Population", "millions", "", "", 1, (20, 50, 100)),
    Measure("Production", "tonnes", "", "", 0, (200, 1000, 5000)),
    Measure("Number of users", "millions", "", "", 1, (10, 50, 200)),
    Measure("Average score", "points", "", "", 1, (10, 50, 100)),
    Measure("Energy use", "GWh", "", "", 0, (500, 2000, 10000)),
]
SHARE_NAMES = ["Share of sales", "Share of respondents", "Share of spending", "Share of time",
               "Market share", "Share of trips"]  # fmt: skip

# Named colors, so a question can ask for one ("What color represents Women?").
COLORS = {"blue": "#2b6cb0", "orange": "#ee8a2a", "green": "#3c9a4c", "red": "#d1453b",
          "purple": "#7a52a3", "gray": "#8a8a8a", "yellow": "#e3b72f", "teal": "#2b9c96",
          "brown": "#8b5a3a", "pink": "#e078b8", "navy blue": "#1d3461",
          "light blue": "#86bfe6", "dark green": "#1f5f36", "light green": "#9fd18b"}  # fmt: skip
LIGHT_COLORS = {"yellow", "light blue", "light green", "pink"}  # dark text on these
PALETTES = [
    ["blue", "orange", "green", "red", "purple", "teal", "brown", "pink"],
    ["navy blue", "light blue", "gray", "orange", "teal", "yellow", "dark green", "pink"],
    ["dark green", "light green", "yellow", "orange", "red", "purple", "gray", "blue"],
    ["teal", "orange", "purple", "yellow", "gray", "blue", "red", "green"],
    ["red", "gray", "navy blue", "light blue", "green", "orange", "brown", "purple"],
]


@dataclass
class WideChart:
    kind: str
    title: str
    subtitle: str | None
    footer: str | None
    noun: str  # what a category is: "country", "year", "activity"
    categories: list[str]
    series: list[tuple[str, list[float]]]  # (name, one value per category)
    measure: Measure
    decimals: int
    labeled: bool  # every value printed on the chart
    line_marks: str  # line charts: "all", "some" (first, last, highest) or "none"
    tick_step: float
    axis_top: float
    colors: list[str]  # color names: one per series, or one per category (pie, donut)

    def read_error(self) -> float:
        """How far a reader may misread one value: 0 when printed, else a tenth of a tick."""
        return 0.0 if self.labeled else self.tick_step / 10


def plural(noun: str) -> str:
    if noun.endswith("y") and noun[-2] not in "aeiou":
        return noun[:-1] + "ies"
    return noun + "s"


def pick_categories(rng: random.Random, kind: str, n: int) -> tuple[str, list[str]]:
    """(noun, n category names). Line charts run over time; horizontal bars get
    the long names; pies split a whole."""
    if kind == "line":
        pools = ["year", "year", "month"]
    elif kind == "hbar":
        pools = ["activity", "sector", "reason", "country", "group", "product"]
    elif kind in ("pie", "donut"):
        pools = ["channel", "sector", "reason", "region", "age group", "product"]
    elif kind == "stacked_hbar":
        pools = ["group", "country", "age group", "activity"]
    else:
        pools = ["year", "month", "country", "region", "team", "age group", "group", "store"]
    pool = rng.choice(pools)
    if pool == "year":
        start = rng.randint(2000, 2026 - n)
        return "year", [str(y) for y in range(start, start + n)]
    if pool == "month":
        n = min(n, 12)
        start = rng.randrange(12 - n + 1)
        return "month", sc.SHORT_MONTHS[start : start + n]
    if pool == "age group":
        return "age group", list(AGE_GROUPS)
    if pool == "product":
        return "product", rng.sample(v.GOODS, n)
    names = {"country": COUNTRIES, "region": sc.REGION_NAMES, "team": sc.TEAM_NAMES,
             "group": GROUPS, "store": v.COMPANY_FIRST, **LONG_LABELS}[pool]  # fmt: skip
    return pool, rng.sample(names, min(n, len(names)))


def draw_values(rng: random.Random, n: int, low: float, high: float, decimals: int,
                half: float | None, distinct: bool) -> list[float]:  # fmt: skip
    """n values in [low, high]: rounded to `decimals`, or multiples of `half`
    (half a tick step) on an unlabeled chart. Distinct when asked and possible."""
    if half:
        grid = [k * half for k in range(math.ceil(low / half), math.floor(high / half) + 1)]
        grid = [round(x, decimals) for x in grid if x > 0] or [round(half, decimals)]
        if distinct and len(grid) >= n:
            return rng.sample(grid, n)
        return [rng.choice(grid) for _ in range(n)]
    values: list[float] = []
    while len(values) < n:
        x = round(rng.uniform(low, high), decimals)
        if x > 0 and not (distinct and x in values):
            values.append(x)
    return values


def walk_values(rng: random.Random, n: int, top: float, decimals: int,
                half: float | None) -> list[float]:  # fmt: skip
    """A line over time: a random walk between 8% and 100% of `top`, each step
    at most 20% of `top`, so the line looks like a series and not like noise."""
    x, values = rng.uniform(0.25, 0.85) * top, []
    for _ in range(n):
        x = min(top, max(0.08 * top, x + rng.uniform(-0.2, 0.2) * top))
        y = round(x / half) * half if half else x
        values.append(round(max(y, half or 10**-decimals), decimals))
    return values


def row_shares(rng: random.Random, k: int, minimum: int) -> list[float]:
    """k whole percentages that sum to 100, each at least `minimum`."""
    spare = 100 - k * minimum
    cuts = sorted(rng.randint(0, spare) for _ in range(k - 1))
    return [float(minimum + b - a) for a, b in zip([0, *cuts], [*cuts, spare], strict=True)]


def pie_shares(rng: random.Random, n: int, decimals: int) -> list[float]:
    """n different shares that sum to exactly 100, each at least 4, in whole
    percent or tenths."""
    scale = 10**decimals
    while True:
        cuts = sorted(rng.sample(range(4 * scale, 100 * scale - 4 * scale), n - 1))
        parts = [b - a for a, b in zip([0, *cuts], [*cuts, 100 * scale], strict=True)]
        if min(parts) >= 4 * scale and len(set(parts)) == n:
            return [p / scale for p in parts]


def series_names(rng: random.Random, k: int, noun: str, cats: list[str]) -> list[str]:
    """Legend names; never a category name, so every question names one bar."""
    if k == 2 and rng.random() < 0.5:
        pair = rng.choice(SERIES_PAIRS)
        if not any(name in c for name in pair for c in cats):  # "Full-time" in "Full-time workers"
            return list(pair)
    if noun != "year" and rng.random() < 0.6:
        start = rng.randint(2015, 2026 - k)
        return [str(y) for y in range(start, start + k)]
    pool = [x for x in sc.REGION_NAMES + sc.TEAM_NAMES if not any(x in c for c in cats)]
    return rng.sample(pool, k)


def title_of(rng: random.Random, kind: str, measure: str, noun: str, cats: list[str]) -> str:
    if noun == "year":
        return rng.choice([f"{measure}, {cats[0]}-{cats[-1]}", f"{measure} by year",
                           f"{measure} from {cats[0]} to {cats[-1]}"])  # fmt: skip
    if kind == "stacked_hbar":
        return rng.choice(["Survey responses by group", f"How respondents answered, by {noun}",
                           "Responses to the survey question"])  # fmt: skip
    year = rng.randint(2010, 2025)
    return rng.choice([f"{measure} by {noun}", f"{measure} by {noun}, {year}",
                       f"{measure} in selected {plural(noun)}", f"{measure} in {year}"])  # fmt: skip


def subtitle_of(rng: random.Random, m: Measure, noun: str) -> str | None:
    if rng.random() < 0.4:
        return None
    if m.unit == "%":
        return rng.choice(["In percent", f"Percent, by {noun}", "Share of the total, in %"])
    if m.unit:
        return rng.choice([f"In {m.unit}", f"{m.name} in {m.unit}", f"Figures in {m.unit}"])
    return rng.choice([f"{m.name}, by {noun}", "Annual figures"])


def footer_of(rng: random.Random) -> str | None:
    """Generic source lines: no real organization is named."""
    if rng.random() < 0.35:
        return None
    year = rng.randint(2012, 2025)
    size = rng.choice([800, 1000, 1200, 1500, 2000, 2500])
    return rng.choice([f"Source: Annual household survey, {year}", "Source: Company reports",
                       "Source: National statistics office",
                       f"Source: Online panel survey of {size:,} adults, {year}",
                       "Source: Industry estimates", "Note: Figures are rounded.",
                       f"Source: Trade association, {year}"])  # fmt: skip


def make_chart(seed: int, kind: str) -> WideChart:
    rng = random.Random(f"{NAMESPACE}/{seed}")
    n = {"bar": rng.randint(3, 10), "hbar": rng.randint(4, 10), "line": rng.randint(5, 12),
         "grouped_bar": rng.randint(3, 6), "stacked_bar": rng.randint(3, 7),
         "stacked_hbar": rng.randint(3, 7), "pie": rng.randint(3, 7),
         "donut": rng.randint(3, 6)}[kind]  # fmt: skip
    noun, cats = pick_categories(rng, kind, n)
    n = len(cats)
    k = {"grouped_bar": rng.choice([2, 2, 3]), "stacked_bar": rng.choice([2, 3, 3, 4]),
         "line": rng.choice([1, 1, 2, 3])}.get(kind, 1)  # fmt: skip
    palette = rng.choice(PALETTES)

    if kind in ("pie", "donut"):
        decimals = 1 if rng.random() < 0.25 else 0
        m = Measure(rng.choice(SHARE_NAMES), "%", "", "%", decimals, (100,))
        series = [(m.name, pie_shares(rng, n, decimals))]
        return WideChart(kind, title_of(rng, kind, m.name, noun, cats), subtitle_of(rng, m, noun),
                         footer_of(rng), noun, cats, series, m, decimals, True, "none", 10.0,
                         100.0, palette[:n])  # fmt: skip

    if kind == "stacked_hbar":
        scale = rng.choice([s for s in ANSWER_SCALES])
        m = Measure("Share of respondents", "%", "", "%", 0, (100,))
        rows = [row_shares(rng, len(scale), 6) for _ in cats]
        series = [(name, [row[j] for row in rows]) for j, name in enumerate(scale)]
        return WideChart(kind, title_of(rng, kind, m.name, noun, cats), subtitle_of(rng, m, noun),
                         footer_of(rng), noun, cats, series, m, 0, True, "none", 10.0, 100.0,
                         palette[: len(scale)])  # fmt: skip

    m = rng.choice(MEASURES)
    top = float(rng.choice(m.tops))
    step = sc.nice_step(top)
    labeled = rng.random() < {"bar": 0.65, "hbar": 0.65, "grouped_bar": 0.5,
                              "stacked_bar": 0.6, "line": 0.4}[kind]  # fmt: skip
    if kind == "grouped_bar" and n * k > 18:
        labeled = False  # too many bars to print every value legibly
    if kind in ("bar", "hbar") and not labeled:
        n, cats = min(n, 8), cats[: min(n, 8)]  # distinct half-step values fit
    line_marks = "none"
    if kind == "line":
        line_marks = "all" if labeled and n * k <= 20 else rng.choice(["some", "none"])
        labeled = line_marks == "all"
    if kind == "stacked_bar" and not labeled:
        step /= 2  # segments are a fraction of the axis: finer ticks give them more values
    decimals = m.decimals if labeled else sc.decimals_of(step / 2)
    half = None if labeled else step / 2
    if kind == "stacked_bar":
        # A labeled segment is at least ~1/3 of its even share of the total, so
        # its label fits inside it.
        share = top / k
        low = 0.35 * share if labeled else 0.2 * share
        values = [draw_values(rng, n, low, share, decimals, half, False) for _ in range(k)]
    elif kind == "line":
        values = [walk_values(rng, n, top, decimals, half) for _ in range(k)]
    else:
        values = [draw_values(rng, n, 0.08 * top, top, decimals, half, True) for _ in range(k)]
    names = series_names(rng, k, noun, cats) if k > 1 else [m.name]
    series = list(zip(names, values, strict=True))
    return WideChart(kind, title_of(rng, kind, m.name, noun, cats), subtitle_of(rng, m, noun),
                     footer_of(rng), noun, cats, series, m, decimals, labeled, line_marks, step,
                     top, palette[:k])  # fmt: skip


# ---------------------------------------------------------------------------
# 2. Questions with exact answers
# ---------------------------------------------------------------------------

# Share of the questions per group, when a chart offers every group.
GROUP_WEIGHTS = {"lookup": 0.28, "extreme": 0.14, "compare": 0.12, "compute": 0.38,
                 "label": 0.08}  # fmt: skip


def num(x: float, decimals: int) -> str:
    """A bare number as ChartQA labels write it: 12.50 -> "12.5", 7.0 -> "7".
    Halves round up (3.905 -> 3.91) whatever the float error in a sum."""
    exact = Decimal(str(round(x, 9)))
    text = str(exact.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def tolerable(exact: float, error: float) -> bool:
    """Does an answer off by `error` still pass relaxed match (within 5%)?"""
    return error == 0 or (exact != 0 and error <= 0.05 * abs(exact))


def unique(values: list[float], x: float) -> bool:
    return sum(abs(y - x) < 1e-9 for y in values) == 1


def yes_no(flag: bool) -> str:
    return "Yes" if flag else "No"


def threshold(rng: random.Random, values: list[float], step: float) -> float | None:
    """A tick value strictly inside the value range that no value equals, for
    "how many are above V" (an unlabeled value is then at least half a step away)."""
    lo, hi = min(values), max(values)
    ticks = [k * step for k in range(math.ceil(lo / step), math.floor(hi / step) + 1)]
    ticks = [t for t in ticks if lo < t < hi and all(abs(t - x) > 1e-9 for x in values)]
    return rng.choice(ticks) if ticks else None


def questions(chart: WideChart, rng: random.Random) -> list[list[str]]:
    """[question, answer, kind]: 5-7 per chart, drawn by GROUP_WEIGHTS from
    every answerable question the chart offers."""
    pool: dict[str, list[tuple[str, str, str]]] = {g: [] for g in GROUP_WEIGHTS}

    def add(group: str, kind: str, q: str, a: str) -> None:
        pool[group].append((q, a, kind))

    if chart.kind in ("pie", "donut"):
        pie_questions(chart, rng, add)
    elif len(chart.series) == 1:
        series_questions(chart, rng, add, 0)
    else:
        multi_questions(chart, rng, add)
    label_questions(chart, rng, add)
    return choose(pool, rng)


def series_questions(chart: WideChart, rng: random.Random, add, j: int) -> None:
    """Questions about one series of a bar, horizontal bar or line chart."""
    cats, vals, d = chart.categories, chart.series[j][1], chart.decimals
    err, step = chart.read_error(), chart.tick_step
    m, noun, nouns = chart.measure.name.lower(), chart.noun, plural(chart.noun)
    time = noun in TIME_NOUNS
    of = "the values in " if time else ""  # "the sum of the values in 2017 and 2020"
    idx = list(range(len(cats)))

    # Lookup: read a value; find the category with a printed value.
    for i in rng.sample(idx, min(3, len(idx))):
        if tolerable(vals[i], err):
            if time:
                q = rng.choice([f"What was the {m} in {cats[i]}?",
                                f"What is the value in {cats[i]}?",
                                f"What value does the chart show for {cats[i]}?"])  # fmt: skip
            else:
                q = rng.choice([f"What is the value of {cats[i]}?",
                                f"What is the {m} of {cats[i]}?",
                                f"What value does the chart show for {cats[i]}?"])  # fmt: skip
            add("lookup", "value", q, num(vals[i], d))
    i = rng.choice(idx)
    if chart.labeled and unique(vals, vals[i]):
        add("lookup", "reverse", f"Which {noun} has a value of {num(vals[i], d)}?", cats[i])

    # Extremes.
    hi, lo = vals.index(max(vals)), vals.index(min(vals))
    if unique(vals, vals[hi]):
        q = f"In which {noun} was the {m} highest?" if time else f"Which {noun} has the highest {m}?"  # fmt: skip
        add("extreme", "max", q, cats[hi])
        if tolerable(vals[hi], err):
            add("extreme", "max_value", f"What is the highest {m} shown?", num(vals[hi], d))
    if unique(vals, vals[lo]):
        q = f"In which {noun} was the {m} lowest?" if time else f"Which {noun} has the lowest {m}?"  # fmt: skip
        add("extreme", "min", q, cats[lo])
        if tolerable(vals[lo], err):
            add("extreme", "min_value", "What is the lowest value in the chart?", num(vals[lo], d))

    # Comparisons (values on an unlabeled chart differ by at least half a step).
    a, b = rng.sample(idx, 2)
    if vals[a] != vals[b]:
        q = (f"Was the {m} higher in {cats[a]} than in {cats[b]}?" if time
             else f"Is the {m} of {cats[a]} greater than that of {cats[b]}?")  # fmt: skip
        add("compare", "compare_yn", q, yes_no(vals[a] > vals[b]))
        add("compare", "compare_which", f"Which is higher, {cats[a]} or {cats[b]}?",
            cats[a] if vals[a] > vals[b] else cats[b])  # fmt: skip

    # Computed: each kept only if a misread of `err` per value stays within 5%.
    a, b = rng.sample(idx, 2)
    diff = abs(vals[a] - vals[b])
    if diff and tolerable(diff, 2 * err):
        q = rng.choice([f"What is the difference between {of}{cats[a]} and {cats[b]}?",
                        f"What is the difference in {m} between {cats[a]} and {cats[b]}?"])  # fmt: skip
        add("compute", "diff", q, num(diff, d))
    a, b = rng.sample(idx, 2)
    if tolerable(vals[a] + vals[b], 2 * err):
        add("compute", "sum", f"What is the sum of {of}{cats[a]} and {cats[b]}?",
            num(vals[a] + vals[b], d))  # fmt: skip
    total, mean = sum(vals), sum(vals) / len(vals)
    if tolerable(total, len(vals) * err):
        add("compute", "total", f"What is the total of all {nouns} shown?", num(total, d))
    if tolerable(mean, err):
        q = rng.choice([f"What is the average value across all {nouns}?",
                        "What is the average of all the values?"])  # fmt: skip
        add("compute", "average", q, num(mean, 2))
    if len(vals) % 2 == 1:
        median = sorted(vals)[len(vals) // 2]
        if tolerable(median, err):
            add("compute", "median", "What is the median value?", num(median, d))
    a, b = rng.sample(idx, 2)
    ratio = vals[a] / vals[b]
    if tolerable(ratio, ratio * (err / vals[a] + err / vals[b])):
        q = (f"What is the ratio of {of}{cats[a]} to the value in {cats[b]}?" if time
             else f"What is the ratio of {cats[a]} to {cats[b]}?")  # fmt: skip
        add("compute", "ratio", q, num(ratio, 2))
    spread = vals[hi] - vals[lo]
    if spread and tolerable(spread, 2 * err):
        add("compute", "max_min", "What is the difference between the highest and the lowest "
            "value?", num(spread, d))  # fmt: skip
    t = threshold(rng, vals, step)
    if t is not None:
        above = rng.random() < 0.6
        count = sum((x > t) if above else (x < t) for x in vals)
        word = "above" if above else "below"
        add("compute", "count_threshold", f"How many {nouns} have a value {word} {num(t, 4)}?",
            str(count))  # fmt: skip
    a, b, c = rng.sample(idx, 3)
    gap = vals[a] + vals[b] - vals[c]
    if abs(gap) > 3 * err and gap != 0:
        add("compute", "sum_compare", f"Is the sum of {of}{cats[a]} and {cats[b]} greater than "
            f"{'the value in ' if time else ''}{cats[c]}?", yes_no(gap > 0))  # fmt: skip
    if time:
        a, b = sorted(rng.sample(idx, 2))
        if abs(vals[b] - vals[a]) > 2 * err and vals[a] != vals[b]:
            add("compute", "trend", f"Did the {m} increase or decrease between {cats[a]} and "
                f"{cats[b]}?", "Increase" if vals[b] > vals[a] else "Decrease")  # fmt: skip


def multi_questions(chart: WideChart, rng: random.Random, add) -> None:
    """Grouped bars, stacked bars, 100% stacked bars and multi-line charts."""
    cats, d = chart.categories, chart.decimals
    names = [s for s, _ in chart.series]
    values = [vals for _, vals in chart.series]
    m, noun, nouns = chart.measure.name.lower(), chart.noun, plural(chart.noun)
    time = noun in TIME_NOUNS
    stacked = chart.kind in ("stacked_bar", "stacked_hbar")
    # A stacked segment is read as top minus bottom: twice the error of one reading.
    err = chart.read_error() * (2 if stacked else 1)
    survey = chart.kind == "stacked_hbar"
    k, n = len(names), len(cats)

    for _ in range(3):
        j, i = rng.randrange(k), rng.randrange(n)
        x = values[j][i]
        if tolerable(x, err):
            if survey:
                q = rng.choice([f'What percentage of {cats[i]} answered "{names[j]}"?',
                                f"What is the share of {names[j]} for {cats[i]}?"])  # fmt: skip
            else:
                q = rng.choice([f"What is the value of {names[j]} in {cats[i]}?",
                                f"What was the {m} for {names[j]} in {cats[i]}?",
                                f"In {cats[i]}, what is the value for {names[j]}?"])  # fmt: skip
            add("lookup", "value", q, num(x, d))

    j = rng.randrange(k)
    vals = values[j]
    hi, lo = vals.index(max(vals)), vals.index(min(vals))
    if unique(vals, vals[hi]):
        q = (f"In which {noun} was {names[j]} highest?" if time
             else f"Which {noun} has the highest value for {names[j]}?")  # fmt: skip
        add("extreme", "max", q, cats[hi])
    if unique(vals, vals[lo]):
        q = (f"In which {noun} was {names[j]} lowest?" if time
             else f"Which {noun} has the lowest value for {names[j]}?")  # fmt: skip
        add("extreme", "min", q, cats[lo])
    i = rng.randrange(n)
    column = [values[jj][i] for jj in range(k)]
    best = column.index(max(column))
    if unique(column, column[best]):
        options = ", ".join(names[:-1]) + f" or {names[-1]}"
        add("extreme", "max_series", f"In {cats[i]}, which is highest: {options}?", names[best])

    j1, j2 = rng.sample(range(k), 2)
    i = rng.randrange(n)
    a, b = values[j1][i], values[j2][i]
    if a != b:
        add("compare", "compare_yn", f"In {cats[i]}, is {names[j1]} greater than {names[j2]}?",
            yes_no(a > b))  # fmt: skip
        if tolerable(abs(a - b), 2 * err):
            add("compute", "diff", f"What is the difference between {names[j1]} and "
                f"{names[j2]} in {cats[i]}?", num(abs(a - b), d))  # fmt: skip
        if tolerable(a + b, 2 * err):
            add("compute", "sum", f"What is the sum of {names[j1]} and {names[j2]} in "
                f"{cats[i]}?", num(a + b, d))  # fmt: skip
        ratio = a / b
        if tolerable(ratio, ratio * (err / a + err / b)):
            add("compute", "ratio", f"What is the ratio of {names[j1]} to {names[j2]} in "
                f"{cats[i]}?", num(ratio, 2))  # fmt: skip

    if chart.kind == "stacked_bar":
        # A stacked bar's total is the top of the bar: one reading.
        i = rng.randrange(n)
        total = sum(values[jj][i] for jj in range(k))
        if tolerable(total, chart.read_error()):
            add("compute", "total", f"What is the total {m} in {cats[i]}?", num(total, d))

    j = rng.randrange(k)
    vals = values[j]
    mean = sum(vals) / n
    if tolerable(mean, err):
        add("compute", "average", f"What is the average of {names[j]} across all {nouns}?",
            num(mean, 2))  # fmt: skip
    a, b = rng.sample(range(n), 2)
    diff = abs(vals[a] - vals[b])
    if diff and tolerable(diff, 2 * err):
        add("compute", "diff", f"What is the difference in {names[j]} between {cats[a]} and "
            f"{cats[b]}?", num(diff, d))  # fmt: skip
    t = threshold(rng, vals, chart.tick_step) if not stacked else None
    if t is not None:
        count = sum(x > t for x in vals)
        add("compute", "count_threshold", f"In how many {nouns} is {names[j]} above "
            f"{num(t, 4)}?", str(count))  # fmt: skip
    if k == 2 or (survey and rng.random() < 0.5):
        gaps = [abs(values[0][i] - values[1][i]) for i in range(n)]
        widest = gaps.index(max(gaps))
        runner_up = sorted(gaps)[-2] if n > 1 else 0
        if gaps[widest] - runner_up > 4 * err and gaps[widest] != runner_up:
            add("compute", "widest_gap", f"In which {noun} is the gap between {names[0]} and "
                f"{names[1]} the largest?", cats[widest])  # fmt: skip
    if time:
        a, b = sorted(rng.sample(range(n), 2))
        if abs(vals[b] - vals[a]) > 2 * err and vals[a] != vals[b]:
            add("compute", "trend", f"Did {names[j]} increase or decrease between {cats[a]} and "
                f"{cats[b]}?", "Increase" if vals[b] > vals[a] else "Decrease")  # fmt: skip


def pie_questions(chart: WideChart, rng: random.Random, add) -> None:
    cats, vals, d = chart.categories, chart.series[0][1], chart.decimals
    noun, nouns = chart.noun, plural(chart.noun)
    idx = list(range(len(cats)))
    for i in rng.sample(idx, min(3, len(idx))):
        q = rng.choice([f"What percentage does {cats[i]} account for?",
                        f"What is the share of {cats[i]}?",
                        f"What percentage of the chart is {cats[i]}?"])  # fmt: skip
        add("lookup", "value", q, num(vals[i], d))
    i = rng.choice(idx)
    add("lookup", "reverse", f"Which {noun} accounts for {num(vals[i], d)}%?", cats[i])
    hi, lo = vals.index(max(vals)), vals.index(min(vals))
    add("extreme", "max", f"Which {noun} has the largest share?", cats[hi])
    add("extreme", "min", f"Which {noun} has the smallest share?", cats[lo])
    add("extreme", "max_value", "What is the largest share in the chart?", num(vals[hi], d))
    a, b = rng.sample(idx, 2)
    add("compare", "compare_yn", f"Is the share of {cats[a]} larger than that of {cats[b]}?",
        yes_no(vals[a] > vals[b]))  # fmt: skip
    add("compute", "diff", f"What is the difference between {cats[a]} and {cats[b]}?",
        num(abs(vals[a] - vals[b]), d))  # fmt: skip
    a, b = rng.sample(idx, 2)
    add("compute", "sum", f"What is the combined share of {cats[a]} and {cats[b]}?",
        num(vals[a] + vals[b], d))  # fmt: skip
    a, b = rng.sample(idx, 2)
    add("compute", "ratio", f"What is the ratio of {cats[a]} to {cats[b]}?",
        num(vals[a] / vals[b], 2))  # fmt: skip
    i = rng.choice(idx)
    add("compute", "rest", f"What share do all {nouns} other than {cats[i]} account for?",
        num(100 - vals[i], d))  # fmt: skip
    add("compute", "max_min", "What is the difference between the largest and the smallest "
        "share?", num(vals[hi] - vals[lo], d))  # fmt: skip
    if len(idx) >= 3:
        a, b, c = rng.sample(idx, 3)
        if vals[a] != vals[b] + vals[c]:
            add("compute", "sum_compare", f"Is {cats[a]} larger than {cats[b]} and {cats[c]} "
                "combined?", yes_no(vals[a] > vals[b] + vals[c]))  # fmt: skip
    t = rng.choice([10, 15, 20, 25, 30])
    if all(abs(x - t) > 1e-9 for x in vals):
        add("compute", "count_threshold", f"How many segments are larger than {t}%?",
            str(sum(x > t for x in vals)))  # fmt: skip


def label_questions(chart: WideChart, rng: random.Random, add) -> None:
    """Counting marks and naming colors."""
    nouns = plural(chart.noun)
    if chart.kind in ("pie", "donut"):
        add("label", "count", "How many segments does the chart have?", str(len(chart.categories)))
        i = rng.randrange(len(chart.categories))
        add("label", "color", f"What color is the {chart.categories[i]} segment?", chart.colors[i])
        add("label", "color_reverse", f"Which {chart.noun} is shown in {chart.colors[i]}?",
            chart.categories[i])  # fmt: skip
        return
    add("label", "count", f"How many {nouns} are shown in the chart?", str(len(chart.categories)))
    if len(chart.series) > 1:
        j = rng.randrange(len(chart.series))
        name, color = chart.series[j][0], chart.colors[j]
        mark = {"line": "line", "stacked_bar": "bar segment",
                "stacked_hbar": "bar segment"}.get(chart.kind, "bar")  # fmt: skip
        add("label", "color", f"What color represents {name}?", color)
        add("label", "color_reverse", f"What does the {color} {mark} represent?", name)


def choose(pool: dict, rng: random.Random) -> list[list[str]]:
    out, seen = [], set()
    n = rng.randint(5, 7)
    while len(out) < n:
        groups = [g for g in pool if pool[g]]
        if not groups:
            break
        g = rng.choices(groups, [GROUP_WEIGHTS[g] for g in groups])[0]
        q, a, kind = pool[g].pop(rng.randrange(len(pool[g])))
        if q not in seen:
            seen.add(q)
            out.append([q, a, kind])
    return out


# ---------------------------------------------------------------------------
# 3. Drawing (matplotlib, Agg)
# ---------------------------------------------------------------------------

# (name, page background, text color, gridline color)
BACKGROUNDS = [("white", "#ffffff", "#222222", "#d9d9d9")] * 5 + [
    ("light gray", "#f2f2f2", "#222222", "#cfcfcf"),
    ("cream", "#fbf7ee", "#2b2b2b", "#ddd6c6"),
    ("pale blue", "#eef3f8", "#1f2a36", "#cdd8e3"),
    ("dark", "#1f2430", "#f0f0f0", "#4a5162"),
]
_added_fonts: set[str] = set()
# A font with no bold file is drawn at its regular weight; matplotlib logs that per title.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


@dataclass
class Look:
    """How one chart is drawn: chosen per seed, recorded with the chart."""

    width: int
    height: int
    font: str
    font_size: float
    background: tuple
    title_align: str  # "left" or "center"
    title_bold: bool
    label_place: str  # bars: "outside" or "inside"
    hide_value_axis: bool  # labeled bars only: values are printed, so no axis
    legend: str  # "top", "right", "inside", "bottom" (pies) or "direct" (lines)
    pie_labels: str  # "outside" names and percents, or "legend" (percents on wedges)
    marker: str
    grid_dashed: bool
    spines: str  # "box", "open" (left and bottom) or "base" (bottom only)
    wrap: int  # characters per line of a long category name


def choose_look(rng: random.Random, chart: WideChart, font: str) -> Look:
    width = rng.randrange(800, 1401, 4)
    tall = chart.kind in ("hbar", "stacked_hbar") and len(chart.categories) > 5
    ratio = rng.uniform(0.75, 1.2) if tall else rng.uniform(0.55, 0.85)
    if chart.kind in ("pie", "donut"):
        ratio = rng.uniform(0.65, 0.95)
    legend = rng.choice(["top", "right", "inside"])
    if chart.kind == "line" and len(chart.series) > 1 and rng.random() < 0.4:
        legend = "direct"
    if chart.kind in ("pie", "donut"):
        legend = rng.choice(["right", "bottom"])
    if chart.kind == "stacked_hbar":
        legend = rng.choice(["top", "bottom"])
    min_share = min(chart.series[0][1]) if chart.kind in ("pie", "donut") else 100
    # Dark marks would vanish on the dark background.
    dark_marks = set(chart.colors) & {"navy blue", "dark green", "brown", "purple"}
    backgrounds = [b for b in BACKGROUNDS if not (dark_marks and b[0] == "dark")]
    return Look(
        width=width, height=int(width * ratio), font=font, font_size=rng.uniform(11, 15),
        background=rng.choice(backgrounds), title_align=rng.choice(["left", "left", "center"]),
        title_bold=rng.random() < 0.7, label_place=rng.choice(["outside", "outside", "inside"]),
        hide_value_axis=chart.labeled and rng.random() < (0.6 if chart.kind == "stacked_hbar"
                                                           else 0.4),
        legend=legend,
        pie_labels="outside" if min_share < 7 else rng.choice(["outside", "legend"]),
        marker=rng.choice(["o", "s", "D", "^"]), grid_dashed=rng.random() < 0.4,
        spines=rng.choice(["box", "open", "open", "base"]), wrap=rng.randint(16, 26),
    )  # fmt: skip


def printed(chart: WideChart, x: float) -> str:
    """A value as a label on the chart: prefix, separators for large numbers, suffix."""
    m = chart.measure
    body = f"{x:,.{chart.decimals}f}" if abs(x) >= 10000 else f"{x:.{chart.decimals}f}"
    return f"{m.prefix}{body}{m.suffix}"


def tick_text(chart: WideChart):
    from matplotlib.ticker import FuncFormatter

    m, decimals = chart.measure, sc.decimals_of(chart.tick_step)
    return FuncFormatter(lambda x, _: f"{m.prefix}{x:,.{decimals}f}{m.suffix}")


def wrap(text: str, width: int) -> str:
    return textwrap.fill(text, width) if len(text) > width else text


def ink_on(color_name: str) -> str:
    return "#222222" if color_name in LIGHT_COLORS else "#ffffff"


def draw_bars(ax, chart: WideChart, look: Look, texts: list[str]) -> None:
    """Single, grouped and stacked bars, vertical or horizontal."""
    horizontal = chart.kind in ("hbar", "stacked_hbar")
    stacked = chart.kind in ("stacked_bar", "stacked_hbar")
    n, k = len(chart.categories), len(chart.series)
    width = 0.7 if stacked or k == 1 else 0.8 / k
    span = 100.0 if chart.kind == "stacked_hbar" else max_extent(chart)
    bottoms = [0.0] * n
    for j, (name, vals) in enumerate(chart.series):
        color_name = chart.colors[j]
        if stacked:
            pos = list(range(n))
        else:
            pos = [i + (j - (k - 1) / 2) * width for i in range(n)]
        size = width if stacked or k == 1 else width * 0.9
        if horizontal:
            bars = ax.barh(pos, vals, height=size, left=bottoms, color=COLORS[color_name],
                           label=name)  # fmt: skip
        else:
            bars = ax.bar(pos, vals, width=size, bottom=bottoms, color=COLORS[color_name],
                          label=name)  # fmt: skip
        if chart.labeled:
            for bar, x, base in zip(bars, vals, bottoms, strict=True):
                bar_label(ax, chart, look, bar, x, base, span, stacked, horizontal, color_name,
                          texts)  # fmt: skip
        if stacked:
            bottoms = [b + x for b, x in zip(bottoms, vals, strict=True)]
    ticks = list(range(n))
    labels = [wrap(c, look.wrap) for c in chart.categories]
    if horizontal:
        ax.set_yticks(ticks, labels)
        ax.invert_yaxis()  # first category on top, as read
    else:
        ax.set_xticks(ticks, labels)
        sc.tilt_long_labels(ax, chart.categories)


def max_extent(chart: WideChart) -> float:
    """The largest bar end: a stacked bar's total, else the largest value."""
    if chart.kind == "stacked_bar":
        return max(sum(col) for col in zip(*[vals for _, vals in chart.series], strict=True))
    return max(max(vals) for _, vals in chart.series)


def bar_label(ax, chart, look, bar, x, base, span, stacked, horizontal, color_name, texts):
    """Print one value: centered in a stacked segment, else inside or past the bar's end."""
    text = printed(chart, x)
    texts.append(text)
    small = look.font_size * (0.8 if len(chart.series) > 2 else 0.9)
    if horizontal:
        mid_y = bar.get_y() + bar.get_height() / 2
        if stacked:
            ax.text(base + x / 2, mid_y, text, ha="center", va="center", fontsize=small,
                    color=ink_on(color_name))  # fmt: skip
        elif look.label_place == "inside" and x > 0.18 * span:
            ax.text(base + x - 0.01 * span, mid_y, text, ha="right", va="center", fontsize=small,
                    color=ink_on(color_name))  # fmt: skip
        else:
            ax.text(base + x + 0.01 * span, mid_y, text, ha="left", va="center", fontsize=small)
        return
    mid_x = bar.get_x() + bar.get_width() / 2
    if stacked:
        ax.text(mid_x, base + x / 2, text, ha="center", va="center", fontsize=small,
                color=ink_on(color_name))  # fmt: skip
    elif look.label_place == "inside" and x > 0.18 * span:
        ax.text(mid_x, base + x - 0.015 * span, text, ha="center", va="top", fontsize=small,
                color=ink_on(color_name))  # fmt: skip
    else:
        ax.text(mid_x, base + x + 0.01 * span, text, ha="center", va="bottom", fontsize=small)


def draw_line(ax, chart: WideChart, look: Look, texts: list[str]) -> None:
    x = list(range(len(chart.categories)))
    span = max_extent(chart)
    for j, (name, vals) in enumerate(chart.series):
        color = COLORS[chart.colors[j]]
        ax.plot(x, vals, marker=look.marker, linewidth=2.2, markersize=6, color=color, label=name)
        marks = []
        if chart.line_marks == "all":
            marks = x
        elif chart.line_marks == "some":
            marks = sorted({0, len(x) - 1, vals.index(max(vals))})
        for i in marks:
            texts.append(printed(chart, vals[i]))
            ax.annotate(printed(chart, vals[i]), (x[i], vals[i]), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=look.font_size * 0.85,
                        color=color if chart.line_marks == "some" else None,
                        bbox={"boxstyle": "round,pad=0.2", "fc": look.background[1],
                              "ec": "none", "alpha": 0.8})  # fmt: skip
        if look.legend == "direct":
            ax.text(x[-1] + 0.15, vals[-1], name, color=color, va="center",
                    fontsize=look.font_size * 0.9)  # fmt: skip
    if look.legend == "direct":
        ax.set_xlim(-0.3, len(x) - 1 + 0.3 + 0.12 * max(len(n) for n, _ in chart.series))
    ax.set_ylim(0, max(chart.axis_top, span * 1.12))
    ax.set_xticks(x, chart.categories)
    sc.tilt_long_labels(ax, chart.categories)


def draw_pie(ax, chart: WideChart, look: Look, texts: list[str]) -> None:
    vals = chart.series[0][1]
    colors = [COLORS[c] for c in chart.colors]
    pct = [f"{num(x, chart.decimals) if chart.decimals == 0 else f'{x:.1f}'}%" for x in vals]
    texts.extend(pct)
    donut = chart.kind == "donut"
    wedge = {"width": 0.42, "edgecolor": look.background[1]} if donut else \
        {"edgecolor": look.background[1], "linewidth": 1.2}  # fmt: skip
    if look.pie_labels == "outside":
        labels = [f"{wrap(c, 18)}\n{p}" if len(c) > 10 else f"{c} {p}"
                  for c, p in zip(chart.categories, pct, strict=True)]  # fmt: skip
        ax.pie(vals, labels=labels, colors=colors, startangle=90, counterclock=False,
               wedgeprops=wedge, labeldistance=1.12)  # fmt: skip
    else:
        wedges, _ = ax.pie(vals, colors=colors, startangle=90, counterclock=False,
                           wedgeprops=wedge)  # fmt: skip
        r = 0.79 if donut else 0.65
        for w, p, c in zip(wedges, pct, chart.colors, strict=True):
            angle = math.radians((w.theta1 + w.theta2) / 2)
            ax.text(r * math.cos(angle), r * math.sin(angle), p, ha="center", va="center",
                    color=ink_on(c), fontsize=look.font_size * 0.9, fontweight="bold")  # fmt: skip
        legend_kw = ({"loc": "center left", "bbox_to_anchor": (1.0, 0.5)} if look.legend == "right"
                     else {"loc": "upper center", "bbox_to_anchor": (0.5, 0.0),
                           "ncol": min(3, len(vals))})  # fmt: skip
        ax.legend(wedges, [wrap(c, 22) for c in chart.categories], frameon=False, **legend_kw)
    if donut and look.pie_labels == "outside":
        ax.text(0, 0, wrap(chart.measure.name, 12), ha="center", va="center",
                fontsize=look.font_size * 0.95)  # fmt: skip
    ax.axis("equal")


def style_value_axis(ax, chart: WideChart, look: Look) -> None:
    """Ticks every step with gridlines (an unlabeled value sits on a half step),
    or no value axis at all when every value is printed."""
    from matplotlib.ticker import MultipleLocator

    horizontal = chart.kind in ("hbar", "stacked_hbar")
    axis = ax.xaxis if horizontal else ax.yaxis
    top = 100.0 if chart.kind == "stacked_hbar" else max(chart.axis_top, max_extent(chart))
    # Room for labels past the longest bar; a 100% bar ends at 100.
    room = 1.15 if chart.labeled and chart.kind != "stacked_hbar" else 1.0
    (ax.set_xlim if horizontal else ax.set_ylim)(0, top * room)
    if look.hide_value_axis and chart.kind != "line":
        axis.set_visible(False)
        return
    axis.set_major_locator(MultipleLocator(chart.tick_step))
    axis.set_major_formatter(tick_text(chart))
    ax.grid(axis="x" if horizontal else "y", color=look.background[3], linewidth=0.9,
            linestyle="--" if look.grid_dashed else "-")  # fmt: skip
    ax.set_axisbelow(True)
    if chart.measure.unit and chart.measure.unit != "%" and not chart.subtitle:
        label = f"{chart.measure.name} ({chart.measure.unit})"
        (ax.set_xlabel if horizontal else ax.set_ylabel)(label)


def style_frame(ax, chart: WideChart, look: Look) -> None:
    horizontal = chart.kind in ("hbar", "stacked_hbar")
    show = {"box": ["top", "right", "left", "bottom"], "open": ["left", "bottom"],
            "base": ["left"] if horizontal else ["bottom"]}[look.spines]  # fmt: skip
    for side, spine in ax.spines.items():
        spine.set_visible(side in show)
        spine.set_color(look.background[2])
    ax.tick_params(colors=look.background[2], length=0 if look.spines == "base" else 3.5)


def add_legend(ax, chart: WideChart, look: Look) -> None:
    if len(chart.series) < 2 or look.legend == "direct":
        return
    k = len(chart.series)
    if look.legend == "top":
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=k, frameon=False)
    elif look.legend == "bottom":
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=k, frameon=False)
    elif look.legend == "right":
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    else:
        ax.legend(loc="best", framealpha=0.9)


def bold_sibling(font_file: str) -> str | None:
    """The bold file next to a regular one (Lato-Regular.ttf -> Lato-Bold.ttf)."""
    path = Path(font_file)
    stem = path.stem.removesuffix("-Regular")
    bold = path.with_name(f"{stem}-Bold{path.suffix}")
    return str(bold) if bold.exists() else None


def register(font_manager, font_file: str) -> str:
    for f in (font_file, bold_sibling(font_file)):
        if f and f not in _added_fonts:
            font_manager.fontManager.addfont(f)
            _added_fonts.add(f)
    return font_manager.FontProperties(fname=font_file).get_name()


def render(chart: WideChart, rng: random.Random, font_file: str | None) -> tuple[bytes, dict]:
    """PNG bytes and how the chart was drawn (look, and every value label printed)."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib import pyplot as plt

    look = choose_look(rng, chart, Path(font_file).name if font_file else "matplotlib default")
    _, page, ink, _ = look.background
    rc = {"font.size": look.font_size, "text.color": ink, "axes.labelcolor": ink,
          "xtick.color": ink, "ytick.color": ink, "axes.facecolor": page,
          "figure.facecolor": page, "savefig.facecolor": page, "legend.labelcolor": ink}  # fmt: skip
    if font_file:
        rc["font.family"] = register(font_manager, font_file)
    texts: list[str] = []
    with plt.rc_context(rc), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # tight_layout notes on outside legends
        fig, ax = plt.subplots(figsize=(look.width / 100, look.height / 100), dpi=100)
        if chart.kind in ("pie", "donut"):
            draw_pie(ax, chart, look, texts)
        else:
            if chart.kind == "line":
                draw_line(ax, chart, look, texts)
            else:
                draw_bars(ax, chart, look, texts)
            style_value_axis(ax, chart, look)
            style_frame(ax, chart, look)
            add_legend(ax, chart, look)
        top = title_block(fig, chart, look)
        bottom = footer_block(fig, chart, look)
        fig.tight_layout(rect=(0.01, bottom, 0.99, top))
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=100, metadata={"Software": None})
        plt.close(fig)
    record = {"font": look.font, "font_size": round(look.font_size, 1),
              "background": look.background[0], "legend": look.legend,
              "title_align": look.title_align, "printed": texts}  # fmt: skip
    return buffer.getvalue(), record


def title_block(fig, chart: WideChart, look: Look) -> float:
    """Title and subtitle above the plot, left-aligned or centered. Returns the
    top of the plot area as a figure fraction."""
    px = look.font_size * 100 / 72  # font size in pixels at 100 dpi
    chars = int(look.width / (px * 1.25 * 0.55))
    title = textwrap.fill(chart.title, chars)
    x, ha = (0.02, "left") if look.title_align == "left" else (0.5, "center")
    y = 1 - 0.4 * px / look.height
    fig.text(x, y, title, ha=ha, va="top", fontsize=look.font_size * 1.3,
             fontweight="bold" if look.title_bold else "normal")  # fmt: skip
    used = (title.count("\n") + 1) * px * 1.3 * 1.25 + 0.4 * px
    if chart.subtitle:
        fig.text(x, 1 - (used + 0.2 * px) / look.height, chart.subtitle, ha=ha, va="top",
                 fontsize=look.font_size * 0.95, alpha=0.8)  # fmt: skip
        used += px * 1.4
    return 1 - (used + 0.5 * px) / look.height


def footer_block(fig, chart: WideChart, look: Look) -> float:
    if not chart.footer:
        return 0.0
    px = look.font_size * 100 / 72
    fig.text(0.02, 0.4 * px / look.height, chart.footer, ha="left", va="bottom",
             fontsize=look.font_size * 0.8, alpha=0.7)  # fmt: skip
    return 1.8 * px / look.height


# ---------------------------------------------------------------------------
# 4. One chart; chunks go through synth_charts.build_chunk
# ---------------------------------------------------------------------------


def render_chart(seed: int, kind: str, font_files: list[str]) -> tuple[bytes, dict]:
    """(PNG bytes, record) for one seed. The record holds the values, the turns
    and each turn's question kind."""
    chart = make_chart(seed, kind)
    rng = random.Random(f"{NAMESPACE}/{seed}/draw")
    font = rng.choice(font_files) if font_files else None
    data, look = render(chart, rng, font)
    qa = questions(chart, random.Random(f"{NAMESPACE}/{seed}/turns"))
    record = {
        "seed": seed,
        "family": kind,
        "labeled": chart.labeled,
        "categories": chart.categories,
        "series": chart.series,
        "decimals": chart.decimals,
        "turns": [[q, a, "chart"] for q, a, _ in qa],
        "kinds": [kind_ for _, _, kind_ in qa],
        **look,
    }
    return data, record

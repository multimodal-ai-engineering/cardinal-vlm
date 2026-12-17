"""v0.3.2 wider synthetic charts (pipeline/synth_charts_wide.py): determinism,
every kind renders, answers recomputed from the drawn values, printed labels,
seed ranges and one build chunk. No network: the bundled DejaVu Sans only."""

import io
import json
import random
import re
import statistics

import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image

from pipeline import synth_charts as sc
from pipeline import synth_charts_wide as w

DEJAVU = "cardinal/data/fonts/DejaVuSans.ttf"
SEED = 30_000_000


def load(name: str) -> dict:
    with open(f"configs/{name}") as f:
        return yaml.safe_load(f)


def test_same_seed_same_chart():
    a = w.render_chart(SEED + 3, "bar", [DEJAVU])
    b = w.render_chart(SEED + 3, "bar", [DEJAVU])
    c = w.render_chart(SEED + 4, "bar", [DEJAVU])
    assert a[0] == b[0] and a[1] == b[1]
    assert a[0] != c[0]


@pytest.mark.parametrize("kind", w.KINDS)
def test_every_kind_renders(kind):
    for seed in (SEED, SEED + 1):
        data, record = w.render_chart(seed, kind, [DEJAVU])
        image = Image.open(io.BytesIO(data))
        assert 800 <= image.width <= 1400 and image.height >= 400, kind
        assert 5 <= len(record["turns"]) <= 7, kind
        assert all(group == "chart" and q and a for q, a, group in record["turns"])
        assert len(record["kinds"]) == len(record["turns"])


def mentions(question: str, names: list[str]) -> list[str]:
    """The names a question mentions, in the order it mentions them."""
    found = []
    for name in names:
        for match in re.finditer(rf"(?<![\w-]){re.escape(name)}(?![\w-])", question):
            found.append((match.start(), name))
    return [name for _, name in sorted(found)]


def number_in(question: str) -> str:
    """The number a reverse lookup asks about: "Which year has a value of 17.9?" -> "17.9"."""
    return re.search(r"([\d.]+)%?\?$", question).group(1)


def check_one_series(chart: w.WideChart, q: str, a: str, kind: str) -> None:
    """Recompute a question about a single-series chart (or a pie) from its values."""
    by_cat = dict(zip(chart.categories, chart.series[0][1], strict=True))
    cats = mentions(q, chart.categories)
    x = [by_cat[c] for c in cats]
    d, values = chart.decimals, chart.series[0][1]
    expected = {
        "value": lambda: w.num(x[0], d),
        "diff": lambda: w.num(abs(x[0] - x[1]), d),
        "sum": lambda: w.num(x[0] + x[1], d),
        "ratio": lambda: w.num(x[0] / x[1], 2),
        "total": lambda: w.num(sum(values), d),
        "average": lambda: w.num(statistics.mean(values), 2),
        "median": lambda: w.num(statistics.median(values), d),
        "max_min": lambda: w.num(max(values) - min(values), d),
        "max": lambda: chart.categories[values.index(max(values))],
        "min": lambda: chart.categories[values.index(min(values))],
        "max_value": lambda: w.num(max(values), d),
        "min_value": lambda: w.num(min(values), d),
        "rest": lambda: w.num(100 - x[0], d),
        "trend": lambda: "Increase" if x[1] > x[0] else "Decrease",
        # A pie asks "A larger than B and C combined?"; bars "sum of A and B greater than C?".
        "sum_compare": lambda: w.yes_no(
            x[0] > x[1] + x[2] if chart.kind in ("pie", "donut") else x[0] + x[1] > x[2]
        ),
        "compare_yn": lambda: "Yes" if x[0] > x[1] else "No",
        "compare_which": lambda: cats[0] if x[0] > x[1] else cats[1],
        "reverse": lambda: next(c for c in chart.categories if w.num(by_cat[c], d) == number_in(q)),
        "count": lambda: str(len(chart.categories)),
    }
    if kind == "count_threshold":
        t = float(re.search(r"(?:above|below|than) ([\d.]+)", q).group(1))
        above = "below" not in q
        assert a == str(sum((v > t) if above else (v < t) for v in values)), q
    elif kind in expected:
        assert a == expected[kind](), (q, a, chart)


def check_multi_series(chart: w.WideChart, q: str, a: str, kind: str) -> None:
    names = [s for s, _ in chart.series]
    table = {s: dict(zip(chart.categories, vals, strict=True)) for s, vals in chart.series}
    cats, series = mentions(q, chart.categories), mentions(q, names)
    d = chart.decimals
    if kind == "value":
        assert a == w.num(table[series[0]][cats[0]], d), q
    elif kind in ("diff", "sum", "ratio") and len(series) == 2:
        x, y = table[series[0]][cats[0]], table[series[1]][cats[0]]
        want = {"diff": w.num(abs(x - y), d), "sum": w.num(x + y, d), "ratio": w.num(x / y, 2)}
        assert a == want[kind], q
    elif kind == "diff":
        assert a == w.num(abs(table[series[0]][cats[0]] - table[series[0]][cats[1]]), d), q
    elif kind == "total":
        assert a == w.num(sum(table[s][cats[0]] for s in names), d), q
    elif kind == "average":
        assert a == w.num(statistics.mean(table[series[0]].values()), 2), q
    elif kind == "max_series":
        column = {s: table[s][cats[0]] for s in names}
        assert a == max(column, key=column.get), q
    elif kind == "compare_yn":
        assert a == ("Yes" if table[series[0]][cats[0]] > table[series[1]][cats[0]] else "No"), q


@pytest.mark.parametrize("seed", range(SEED, SEED + 80))
def test_answers_follow_from_the_values(seed):
    kind = w.KINDS[seed % len(w.KINDS)]
    chart = w.make_chart(seed, kind)
    qa = w.questions(chart, random.Random(seed))
    assert len({q for q, _, _ in qa}) == len(qa)
    for q, a, k in qa:
        if chart.kind in ("pie", "donut") or len(chart.series) == 1:
            check_one_series(chart, q, a, k)
        else:
            check_multi_series(chart, q, a, k)


@pytest.mark.parametrize("seed", range(SEED, SEED + 40))
def test_value_answers_are_printed_or_on_the_grid(seed):
    """A labeled chart prints the value asked for; an unlabeled one has it on a
    half tick step, readable from the gridlines."""
    kind = w.KINDS[seed % len(w.KINDS)]
    _, record = w.render_chart(seed, kind, [DEJAVU])
    chart = w.make_chart(seed, kind)
    printed = {float(re.sub(r"[^\d.]", "", t)) for t in record["printed"]}
    if chart.labeled:
        for (_, a, _), k in zip(record["turns"], record["kinds"], strict=True):
            if k == "value":
                assert float(a) in printed, (a, record["printed"])
    else:
        half = chart.tick_step / 2
        for _, vals in chart.series:
            assert all(abs(x / half - round(x / half)) < 1e-6 for x in vals)


def test_shares_sum_to_100():
    for seed in range(SEED, SEED + 20):
        assert abs(sum(w.make_chart(seed, "pie").series[0][1]) - 100) < 1e-9
        chart = w.make_chart(seed, "stacked_hbar")
        for i in range(len(chart.categories)):
            assert sum(vals[i] for _, vals in chart.series) == 100


def test_unlabeled_questions_stay_within_relaxed_tolerance():
    """Every numeric answer on an unlabeled chart is at least 20 read errors
    (a tenth of a tick each) away from zero."""
    for seed in range(SEED, SEED + 200):
        chart = w.make_chart(seed, w.KINDS[seed % 5])  # bar, hbar, line, grouped, stacked
        if chart.labeled:
            continue
        for _, a, kind in w.questions(chart, random.Random(seed)):
            if kind in ("value", "max_value", "min_value", "average", "median"):
                assert float(a) >= 20 * chart.read_error() - 1e-9, (kind, a)


def test_seeds_disjoint_from_v03_charts():
    new, old = load("pipeline_v032_charts.yaml")["synth"], load("pipeline_v03_charts.yaml")["synth"]
    ranges = [range(new["seed_start"], new["seed_start"] + new["charts"]),
              range(old["seed_start"], old["seed_start"] + old["charts"]),
              range(old["heldout"]["seed_start"],
                    old["heldout"]["seed_start"] + old["heldout"]["charts"])]  # fmt: skip
    for i, a in enumerate(ranges):
        for b in ranges[i + 1 :]:
            assert a.stop <= b.start or b.stop <= a.start
    assert new["source"] != old["source"]
    assert set(new["families"]) <= set(w.KINDS)
    assert "lollipop" not in new["families"]  # one held-out kind stays unseen


def test_build_chunk_writes_catalog_and_shards(tmp_path):
    cfg = load("pipeline_v032_charts.yaml")
    cfg["synth"].update(charts=3, chunk_charts=3, font_dir="cardinal/data/fonts",
                        fonts=[{"file": "DejaVuSans.ttf"}])  # fmt: skip
    cfg["catalog"].update(build_dir=str(tmp_path / "catalog"),
                          build_shards_dir=str(tmp_path / "shards"))  # fmt: skip
    stats = sc.build_chunk(cfg, 0, w.render_chart)
    assert stats["charts"] == 3 and stats["turns"] >= 15
    assert sum(v for k, v in stats.items() if k.startswith("kind/")) == stats["turns"]
    rows = pq.read_table(tmp_path / "catalog/parts/s3c_synth_charts_0000.parquet").to_pylist()
    assert [r["source_id"] for r in rows] == [SEED, SEED + 1, SEED + 2]
    assert all(r["source"] == "s3c_synth_charts" and json.loads(r["qa"]) for r in rows)

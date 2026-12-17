"""v0.3 data: synthetic charts (determinism, exact answers, held-out separation),
circular multiple-choice copies, capped mixtures, the aspect-ratio report,
pages drawn at 1536 px, merge3 extra parts and the v0.3 config pairs.
No network: charts use matplotlib's own font or the bundled DejaVu Sans."""

import io
import json
import random
import re
from collections import Counter

import lance
import pytest
import yaml
from PIL import Image

from pipeline import aspect_report, mcq3, merge3, select
from pipeline import synth_charts as sc
from pipeline.lance_io import ImageStore

DEJAVU = "cardinal/data/fonts/DejaVuSans.ttf"
ALL_FAMILIES = sc.TRAIN_FAMILIES + sc.HELDOUT_FAMILIES


def load(name: str) -> dict:
    with open(f"configs/{name}") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Synthetic charts
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def charts():
    """One chart of every family, two seeds each: (family, png bytes, record)."""
    out = []
    for i, family in enumerate(ALL_FAMILIES * 2):
        data, record = sc.render_chart(i, family, [DEJAVU])
        out.append((family, data, record))
    return out


def test_same_seed_same_chart():
    a = sc.render_chart(3, "bar", [DEJAVU])
    b = sc.render_chart(3, "bar", [DEJAVU])
    c = sc.render_chart(4, "bar", [DEJAVU])
    assert a[0] == b[0] and a[1] == b[1]
    assert a[0] != c[0]


def test_every_family_renders(charts):
    for family, data, record in charts:
        image = Image.open(io.BytesIO(data))
        assert 400 <= image.width <= 1700 and image.height >= 200, family
        assert 4 <= len(record["turns"]) <= 7, family


@pytest.mark.parametrize("seed", range(40))
def test_answers_follow_from_the_values(seed):
    family = ALL_FAMILIES[seed % len(ALL_FAMILIES)]
    chart = sc.make_chart(seed, family)

    values = chart.series[0][1]
    by_cat = dict(zip(chart.categories, values, strict=True))
    for q, a, kind in sc.questions(chart, random.Random(seed)):
        if kind in ("value", "axis"):
            cat = re.search(r"show for (.+?)(?: for .+)?\?$", q).group(1)
            assert a == sc.fmt(by_cat[cat], chart.decimals)
        elif kind == "max":
            assert a == chart.categories[values.index(max(values))]
        elif kind == "min":
            assert a == chart.categories[values.index(min(values))]
        elif kind == "count":
            assert a == str(len(chart.categories))
        elif kind == "sum":
            assert a == sc.fmt(sum(values), chart.decimals)
    assert len(set(values)) == len(values)  # max and min have one answer


@pytest.mark.parametrize("seed", range(30))
def test_unlabeled_values_sit_on_half_steps(seed):
    chart = sc.make_chart(seed, "bar")
    if chart.labeled:
        return
    half = chart.tick_step / 2
    for x in chart.series[0][1]:
        assert abs(x / half - round(x / half)) < 1e-6


def test_pie_shares_sum_to_100():
    for seed in range(20):
        shares = sc.make_chart(seed, "pie").series[0][1]
        assert sum(shares) == 100 and len(set(shares)) == len(shares)


def test_table_transcription_matches_cells():
    for seed in range(10):
        chart = sc.make_chart(seed, "table")
        md = sc.markdown(chart)
        for cat, x in zip(chart.categories, chart.series[0][1], strict=True):
            assert f"| {cat} | {sc.fmt(x, chart.decimals)} |" in md


def test_heldout_families_and_seeds_never_trained():
    cfg = load("pipeline_v03_charts.yaml")["synth"]
    held = cfg["heldout"]
    assert not set(held["heldout_families"]) & set(cfg["families"])
    train = range(cfg["seed_start"], cfg["seed_start"] + cfg["charts"])
    heldout = range(held["seed_start"], held["seed_start"] + held["charts"])
    assert train.stop <= heldout.start
    # Odd held-out seeds draw from the held-out families: half the eval set.
    fams = [sc.family_of(s // 2, held["heldout_families"] if s % 2 else cfg["families"])
            for s in heldout]  # fmt: skip
    assert sum(f in held["heldout_families"] for f in fams) == held["charts"] // 2


def test_build_heldout_rows(tmp_path):
    cfg = load("pipeline_v03_charts.yaml")
    cfg["synth"]["heldout"]["charts"] = 4
    cfg["synth"]["font_dir"] = "cardinal/data/fonts"
    cfg["synth"]["fonts"] = [{"file": "DejaVuSans.ttf"}]
    rows = sc.build_heldout(cfg)
    assert [r["unseen_family"] for r in rows] == [False, True, False, True]
    for r in rows:
        qa = json.loads(r["qa"])
        assert qa and all(len(t) == 3 for t in qa)
        assert Image.open(io.BytesIO(r["image"])).format == "JPEG"


# ---------------------------------------------------------------------------
# Circular multiple choice
# ---------------------------------------------------------------------------


def option_texts(prompt: str) -> list[str]:
    return [m.group(2) for m in re.finditer(r"^\(?([A-F])[).] (.+)$", prompt, flags=re.MULTILINE)]


def correct_text(row: dict) -> str:
    prompt, answer, _ = json.loads(row["qa"])[0]
    return option_texts(prompt)["ABCDEF".index(answer.strip("()"))]


def stage2_rows(n: int = 200) -> list[dict]:
    turns = [["How many cubes are there?", "3", "cauldron_clevr"],
             ["What color is the bus?", "red", "vqav2"],
             ["What color is the car?", "blue", "vqav2"],
             ["Is it raining?", "No.", "vqav2"]]  # fmt: skip
    return [{"id": f"coco/{i}", "source": "coco_train2017", "sha256": f"s{i}", "qa": json.dumps(
        [[q, ["red", "blue", "green", "white"][i % 4] if "color" in q else a, g]
         for q, a, g in turns])} for i in range(n)]  # fmt: skip


def test_rotate_moves_the_answer_with_its_option():
    options = ["w", "x", "y", "z"]
    for position in range(4):
        for shift in range(4):
            rotated, moved = mcq3.rotate(options, position, shift)
            assert rotated[moved] == options[position]


def test_circular_copies_keep_the_answer_and_vary_the_letter():
    cfg = {"max_answer_words": 3, "quotas": {"vqav2": 150, "cauldron_clevr": 50},
           "circular_copies": 2}  # fmt: skip
    out, stats = mcq3.build(stage2_rows(), cfg, seed=0)
    originals = {r["id"]: r for r in out if "/rot" not in r["id"]}
    copies = [r for r in out if "/rot" in r["id"]]
    assert len(originals) == 200 and copies and stats["circular_copies"] == len(copies)
    letters_per_question: dict = {}
    for r in copies:
        source = originals[r["id"].rsplit("/rot", 1)[0]]
        assert correct_text(r) == correct_text(source)  # same right option text
        assert sorted(option_texts(json.loads(r["qa"])[0][0])) == sorted(
            option_texts(json.loads(source["qa"])[0][0])
        )  # same options, other order
        assert r["sha256"] == source["sha256"]  # same image: no new image to decontaminate
        letters_per_question.setdefault(source["id"], {mcq3.correct_letter(source)}).add(
            mcq3.correct_letter(r)
        )
    assert all(len(v) > 1 for v in letters_per_question.values())  # the letter changes
    n_options = Counter(len(option_texts(json.loads(r["qa"])[0][0])) for r in originals.values())
    expected = sum(n * min(k - 1, 2) for k, n in n_options.items())
    assert len(copies) == expected


def test_no_circular_copies_by_default_and_v02_rows_unchanged():
    cfg = {"max_answer_words": 3, "quotas": {"vqav2": 100}}
    a, _ = mcq3.build(stage2_rows(), cfg, seed=0)
    b, _ = mcq3.build(stage2_rows(), cfg | {"circular_copies": 0}, seed=0)
    c, _ = mcq3.build(stage2_rows(), cfg | {"circular_copies": 2}, seed=0)
    assert a == b
    assert [r for r in c if "/rot" not in r["id"]] == a  # copies are added, nothing else moves


# ---------------------------------------------------------------------------
# Select caps, aspect bands, pages at 1536 px, merge extra parts
# ---------------------------------------------------------------------------


def test_capped_counts_do_not_couple_sources():
    available = Counter({"a": 100, "b": 5, "c": 40})
    assert select.capped_counts(available, {"a": 50, "b": 1000, "c": 0}) == {"a": 50, "b": 5}
    # The weighted mixture lets the small source shrink the others; caps do not.
    assert select.mixture_counts(available, {"a": 50, "b": 1000})["a"] < 50


def test_aspect_bands_and_recovered_rows():
    rows = [{"source": "t", "width": 100, "height": h} for h in (100, 290, 350, 500, 800, 950)]
    bands = aspect_report.count_bands(rows)
    assert bands["t"] == {"1-3": 2, "3-4": 1, "4-6": 1, "6-9": 1, ">9": 1, "total": 6}
    assert aspect_report.recovered(bands) == {"t": 3}


def test_pages_drawn_at_1536():
    from pipeline import pack
    from pipeline import synth_pages as sp

    fonts = sp.font_choices(
        [{"style": "sans", "file": "DejaVuSans.ttf", "bold_file": "DejaVuSans-Bold.ttf"}],
        str(sp.BUNDLED_FONTS),
    )
    scfg = load("pipeline_v03_synth.yaml")["synth"]
    data, record = sp.render_page(3, "invoice", fonts, scfg["legibility"],
                                  pack.load_tokenizer(), scfg["fit"])  # fmt: skip
    assert max(record["width"], record["height"]) == 1536
    assert Image.open(io.BytesIO(data)).size == (record["width"], record["height"])
    assert scfg["legibility"]["min_cap_px"] <= record["cap_px"] <= scfg["legibility"]["max_cap_px"]
    assert record["grid"] == (3, 3) or max(record["grid"]) == 3


def test_merge_adds_extra_parts(tmp_path):
    from tests.test_merge3 import part

    part(tmp_path, "docs", "s3_doclaynet", 3, None)
    part(tmp_path, "stage2", "doclaynet", 10, None)
    part(tmp_path, "charts", "s3v_synth_charts", 4, None)
    cfg = {
        "dataset_uri": str(tmp_path / "stage3.lance"),
        "images_uri": str(tmp_path / "images.lance"),
        "runs_dir": str(tmp_path / "runs"),
        "seed": 0,
        "merge": {
            "variant": "v03_stage3_mix",
            "docs": {"config": "docs.yaml", "tag": "tagged"},
            "replay": {"config": "stage2.yaml", "tag": "tagged", "rows": 2},
            "extra": [{"config": "charts.yaml", "tag": "tagged"}],
            "text_only": [],
        },
    }
    stats = merge3.run(cfg, configs_dir=str(tmp_path))
    assert stats["rows_out"] == 9 and stats["rows_by_source"]["s3v_synth_charts"] == 4
    rows = lance.dataset(cfg["dataset_uri"], version="v03_stage3_mix").to_table().to_pylist()
    chart = next(r for r in rows if r["source"] == "s3v_synth_charts")
    assert ImageStore(cfg["images_uri"]).get([chart["sha256"]])[0].startswith(b"bytes-charts")


@pytest.mark.parametrize("pipeline, track", [("pipeline_v03_stage3.yaml", "track_b_v03_stage3.yaml"),
                                             ("pipeline_v03_stage3b.yaml", "track_b_v03_stage3b.yaml"),
                                             ("pipeline_v03_stage1.yaml", "track_b_v03_stage1.yaml"),
                                             ("pipeline_v03_stage2.yaml", "track_b_v03_stage2.yaml")])  # fmt: skip
def test_pipeline_and_track_pack_blocks_agree(pipeline, track):
    p, t = load(pipeline)["pack"], load(track)["pack"]
    for key in ("packed_uri", "seq_len", "image_tokens", "tiling"):
        assert p.get(key) == t.get(key), key
    assert f"packed_{p['variants'][0]}" == load(track)["train"]["epoch_of"]


def test_synth_fit_matches_stage3b_pack():
    fit = load("pipeline_v03_synth.yaml")["synth"]["fit"]
    pack = load("track_b_v03_stage3b.yaml")["pack"]
    assert fit["seq_len"] == pack["seq_len"] and fit["image_tokens"] == pack["image_tokens"]
    assert {k: pack["tiling"][k] for k in fit["tiling"]} == fit["tiling"]


def test_v03_sources_are_tiled():
    sources = set(load("track_b_v03_stage3b.yaml")["pack"]["tiling"]["sources"])
    docs = {s["name"] for s in load("pipeline_v03_docs.yaml")["sources"]}
    assert docs | {"s3v_synth_charts", "s3b_synth_pages"} <= sources

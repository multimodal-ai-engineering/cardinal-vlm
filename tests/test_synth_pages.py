"""Synthetic pages (pipeline/synth_pages.py): determinism, answers on the page,
length caps, legibility, multiple choice, the held-out set, and the exact-match
normalization of eval/track_b_eval.py. Only the bundled DejaVu fonts are used,
so the tests need no network."""

import io
import json
import random
from collections import Counter

import pytest
from PIL import Image

from pipeline import mcq3, merge3b, pack
from pipeline import synth_pages as sp
from pipeline import synth_values as v

FONTS = [{"style": "sans", "file": "DejaVuSans.ttf", "bold_file": "DejaVuSans-Bold.ttf"}]
LEGIBILITY = {"min_cap_px": 8, "max_cap_px": 13}
FIT = {
    "seq_len": 1024,
    "image_tokens": 49,
    "image_token_id": -200,
    "tiling": {"tile_size": 224, "max_grid": 3, "max_side": 672},
}
TRAIN_FAMILIES = [
    "invoice",
    "receipt",
    "form",
    "memo",
    "letter",
    "timetable",
    "price_list",
    "report",
]
ALL_FAMILIES = TRAIN_FAMILIES + ["shipping_label", "bank_statement"]


@pytest.fixture(scope="module")
def fonts():
    return sp.font_choices(FONTS, str(sp.BUNDLED_FONTS))


@pytest.fixture(scope="module")
def tokenizer():
    return pack.load_tokenizer()  # SmolLM2 tokenizer from the local cache


@pytest.fixture(scope="module")
def pages(fonts, tokenizer):
    """Two pages of every family: (family, jpeg bytes, record)."""
    out = []
    for i, family in enumerate(ALL_FAMILIES * 2):
        data, record = sp.render_page(i, family, fonts, LEGIBILITY, tokenizer, FIT)
        out.append((family, data, record))
    return out


def page_text(record: dict) -> str:
    return " ".join(record["lines"])


def test_same_seed_same_page(fonts, tokenizer):
    a = sp.render_page(7, "invoice", fonts, LEGIBILITY, tokenizer, FIT)
    b = sp.render_page(7, "invoice", fonts, LEGIBILITY, tokenizer, FIT)
    c = sp.render_page(8, "invoice", fonts, LEGIBILITY, tokenizer, FIT)
    assert a[0] == b[0] and a[1] == b[1]
    assert a[0] != c[0]


def test_every_field_answer_is_printed(pages):
    for family, _, record in pages:
        text = page_text(record)
        assert record["fields"], family
        for f in record["fields"]:
            assert f["answer"] in text, (family, f)
            assert f["kind"] in ("amount", "number", "date", "time", "id", "phone", "name", "text")


def test_turns_transcribe_then_fields(pages):
    for family, _, record in pages:
        transcribe, *fields = record["turns"]
        assert transcribe[2] == "transcribe"
        n = record["n_transcribed"]
        assert transcribe[1] == "\n".join(record["lines"][:n])
        if n == len(record["lines"]):
            assert transcribe[0] == sp.TRANSCRIBE
        else:
            assert transcribe[0] == sp.TRANSCRIBE_FIRST.format(n=n)
        # 3-5 field questions, multiple choice up to 5 turns in all: one conversation.
        assert 3 <= record["n_fields"] <= 5 and len(fields) <= 5, family
        assert all(t[2] == "fields" for t in fields)
        plain = [
            t
            for t in fields
            if not t[0].endswith(mcq3.MMBENCH_SUFFIX) and mcq3.CVBENCH_SUFFIX not in t[0]
        ]
        assert len(plain) == record["n_fields"]
        for q, a, _ in plain:
            assert a in page_text(record), (q, a)


def test_samples_fit_the_sequence(pages, tokenizer):
    for family, _, record in pages:
        grid = tuple(record["grid"])
        groups = {}
        for turn in record["turns"]:
            groups.setdefault(turn[2], []).append(turn)
        for turns in groups.values():
            assert sp.sample_length(turns, grid, tokenizer, FIT) <= FIT["seq_len"], family


def test_long_page_transcribes_first_lines(fonts, tokenizer):
    """With a short sequence the transcription prompt names how many lines it covers."""
    fit = FIT | {"seq_len": 600}
    _, record = sp.render_page(0, "invoice", fonts, LEGIBILITY, tokenizer, fit)
    question, answer, _ = record["turns"][0]
    n = record["n_transcribed"]
    assert n < record["n_lines"]
    assert question == f"Transcribe the first {n} lines of text on this page."
    assert answer.split("\n") == record["lines"][:n]
    assert sp.sample_length([record["turns"][0]], tuple(record["grid"]), tokenizer, fit) <= 600


def test_pages_are_legible_and_stored_at_tiling_size(pages):
    for family, data, record in pages:
        image = Image.open(io.BytesIO(data))
        assert image.size == (record["width"], record["height"])
        assert max(image.size) <= 672
        assert max(image.size) / min(image.size) <= 3.0, family  # validate's aspect limit
        assert record["cap_px"] >= LEGIBILITY["min_cap_px"]
        assert abs(record["effects"]["tilt"]) <= 2.0


def test_multiple_choice_options(pages):
    seen = 0
    for _, _, record in pages:
        for question, answer, _ in record["turns"][1:]:
            if mcq3.CVBENCH_SUFFIX in question:
                options = [line[4:] for line in question.split("\n")[1:]]
                letter = answer.strip("()")
            elif question.endswith(mcq3.MMBENCH_SUFFIX):
                options = [line[3:] for line in question.split("\n")[1:-1]]
                letter = answer
            else:
                continue
            seen += 1
            assert 3 <= len(options) <= 4
            right = options[mcq3.LETTERS.index(letter)]
            assert right in page_text(record)
            assert len({v.normalize_exact(o) for o in options}) == len(options)
    assert seen > 0


def test_near_misses_change_one_digit_and_stay_plausible():
    rng = random.Random(0)
    for answer, kind in [
        ("$1,234.50", "amount"),
        ("08:15", "time"),
        ("03/14/2026", "date"),
        ("INV-2041-0087", "id"),
        ("312.00 EUR", "amount"),
        ("7", "number"),
    ]:
        wrong = v.near_misses(answer, kind, rng, 3)
        assert len(wrong) == 3, (answer, wrong)
        for w in wrong:
            assert v.normalize_exact(w) != v.normalize_exact(answer)
            assert v.plausible(w)
            if kind in ("time", "date", "id"):  # the format stays: same length, digits moved
                assert len(w) == len(answer)
                assert [c.isdigit() for c in w] == [c.isdigit() for c in answer]
    assert not v.plausible("08:75") and not v.plausible("13/41/2026")


def test_normalize_exact():
    n = v.normalize_exact
    assert n("$1,234.50") == n("1234.50") == n("1,234.50 USD") == n(" 1234.50. ")
    assert n("€312.00") == n("312.00 EUR") == "312.00"
    assert n("Total Due") == n("total   due!")
    assert n("312") != n("312.00")  # decimals are part of the reading
    assert n("12,5") == "12,5"  # a comma not followed by three digits stays
    assert n("INV-2041-0087") == "inv-2041-0087"


def test_eval_exact_match_uses_the_same_normalization():
    from eval.track_b_eval import TASKS, exact_match

    assert "synth_pages" in TASKS
    assert exact_match("The total is $312.00", "312.00") is False  # exact, not contains
    assert exact_match("$1,234.50.", "1234.50")
    assert exact_match("08:15", "08:15 ") and not exact_match("09:15", "08:15")


def test_held_out_scans_are_not_in_the_value_lists():
    """scripts/ood_scans.py pages stay out of training: none of their names is drawn."""
    words = set(v.FIRST_NAMES + v.LAST_NAMES + v.TOWN_STARTS + v.STORE_KINDS + v.COMPANY_FIRST)
    for name in ("Jordan", "Lee", "Denver", "Harbor", "CORNER", "Example", "Bakery"):
        assert name not in words and name.upper() not in words


def test_heldout_set(fonts, tokenizer, tmp_path):
    cfg = {
        "synth": {
            "families": TRAIN_FAMILIES,
            "fonts": FONTS,
            "font_dir": str(sp.BUNDLED_FONTS),
            "legibility": LEGIBILITY,
            "fit": FIT,
            "heldout": {
                "pages": 6,
                "seed_start": 10_000_000,
                "heldout_families": ["shipping_label", "bank_statement"],
                "questions_per_page": 3,
            },
        },
        "catalog": {"max_side": 672, "jpeg_quality": 90},
    }
    rows = sp.build_heldout(cfg, tokenizer)
    assert len(rows) == 6
    assert Counter(r["unseen_family"] for r in rows) == {True: 3, False: 3}
    assert {r["family"] for r in rows if r["unseen_family"]} <= {"shipping_label", "bank_statement"}
    for r in rows:
        assert r["seed"] >= 10_000_000
        qa = json.loads(r["qa"])
        assert len(qa) == 3 and all(len(t) == 3 for t in qa)
        assert max(Image.open(io.BytesIO(r["image"])).size) <= 672


def test_replay_sample_keeps_part_shares():
    rows = (
        [{"id": f"d{i}", "source": "s3_doclaynet", "sha256": "x"} for i in range(500)]
        + [{"id": f"r{i}", "source": "vqav2", "sha256": "x"} for i in range(300)]
        + [{"id": f"mc/{i}", "source": "vqav2", "sha256": "x"} for i in range(80)]
        + [{"id": f"t{i}", "source": "text_dolly", "sha256": None} for i in range(120)]
    )
    sample, quotas = merge3b.stratified_sample(rows, 100, seed=0)
    assert quotas == {"docs": 50, "stage2_replay": 30, "multiple_choice": 8, "text_only": 12}
    assert Counter(merge3b.part_of(r) for r in sample) == quotas
    assert sample == merge3b.stratified_sample(rows, 100, seed=0)[0]
    assert sum(merge3b.part_quotas(Counter(a=1, b=1, c=1), 100).values()) == 100


def test_stage3b_configs_agree_on_tiling():
    """The pack config, the trainer config and the page builder's fit must match."""
    from pipeline.common import load_config

    train = load_config("configs/track_b_stage3b.yaml")["pack"]
    pipe = load_config("configs/pipeline_stage3b.yaml")["pack"]
    fit = load_config("configs/pipeline_stage3b_synth.yaml")["synth"]["fit"]
    for key in ("packed_uri", "tokenizer", "seq_len", "image_tokens", "image_token_id", "tiling"):
        assert pipe[key] == train[key], key
    for key in ("seq_len", "image_tokens", "image_token_id"):
        assert fit[key] == train[key], key
    assert all(fit["tiling"][k] == train["tiling"][k] for k in fit["tiling"])
    assert "s3b_synth_pages" in train["tiling"]["sources"]


def test_replay_from_the_v031_mix_keeps_pages_as_their_own_part():
    row = {"sha256": "ab", "id": "s3b_synth_pages/1", "source": "s3b_synth_pages"}
    assert merge3b.part_of(row) == "pages"
    assert merge3b.part_of({**row, "source": "s3v_synth_charts"}) == "docs"

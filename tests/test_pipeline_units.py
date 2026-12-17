"""Unit tests for the rules in stages 4-7 that the smoke test cannot pin down."""

from collections import Counter

import numpy as np

from pipeline import decontaminate, dedup, pack, select

CFG = {
    "decontaminate": {"phash_skip_sources": [], "phash_max_distance": 4, "ngram": 13},
}

LONG_EVAL = "A man in a red shirt rides a brown horse along the beach at sunset near the pier."
SHORT_EVAL = "A cat sleeping on a laptop."


def manifest():
    n = CFG["decontaminate"]["ngram"]
    captions = [LONG_EVAL, SHORT_EVAL]
    return {
        "sha256": {"eval-hash": "eval/1"},
        "phash": np.array([], dtype=np.uint64),
        "phash_ids": [],
        "ngrams": set().union(*(decontaminate.ngrams(c, n) for c in captions)),
        "short_captions": {decontaminate.words(SHORT_EVAL)},
    }


def row(captions, sha="train-hash"):
    return {
        "id": "r",
        "source": "coco_train2017",
        "sha256": sha,
        "phash": "0" * 16,
        "text": captions[0],
        "captions": captions,
        "injected": None,
        "image": b"",
    }


def test_caption_match_drops_only_that_caption():
    clean = "Two dogs run across a green field."
    kept, gone, dropped = decontaminate.clean_row(row([LONG_EVAL, clean]), manifest(), CFG)
    assert gone is None and dropped == 1
    assert kept["captions"] == [clean] and kept["text"] == clean


def test_short_eval_caption_needs_exact_match():
    near = "A cat sleeping on a laptop keyboard."
    kept, _, dropped = decontaminate.clean_row(
        row([near, "a cat sleeping on a LAPTOP"]), manifest(), CFG
    )
    assert dropped == 1 and kept["captions"] == [near]


def test_all_captions_matched_drops_row():
    kept, gone, dropped = decontaminate.clean_row(row([SHORT_EVAL]), manifest(), CFG)
    assert kept is None and gone["reason"] == "eval_caption_ngram" and dropped == 1


def test_hash_match_drops_row():
    kept, gone, _ = decontaminate.clean_row(
        row(["Clean text here."], sha="eval-hash"), manifest(), CFG
    )
    assert kept is None and gone["reason"] == "eval_sha256"


def test_semantic_dedup_keeps_first_of_cluster():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.99, 0.141, 0.0])  # cosine 0.99 with a
    c = np.array([0.0, 1.0, 0.0])
    rows = [
        {"id": i, "embedding": e, "injected": None, "image": b""}
        for i, e in [("a", a), ("b", b / np.linalg.norm(b)), ("c", c)]
    ]
    rows.append({"id": "track_a", "embedding": None, "injected": None, "image": b""})
    kept, removed = dedup.drop_semantic(rows, threshold=0.95)
    assert [r["id"] for r in kept] == ["a", "c", "track_a"]
    assert [(r["id"], r["match"]) for r in removed] == [("b", "a")]


def test_mixture_downsamples_to_weights_without_repeats():
    counts = select.mixture_counts(
        Counter(coco=1800, track_a=480, injected=5), {"coco": 0.75, "track_a": 0.25}
    )
    assert counts == {"coco": 1440, "track_a": 480}


def test_first_fit_decreasing_respects_capacity():
    lengths = [300, 200, 200, 120, 100, 80]
    bins = pack.first_fit_decreasing(lengths, capacity=512)
    assert sorted(i for b in bins for i in b) == list(range(len(lengths)))
    assert all(sum(lengths[i] for i in b) <= 512 for b in bins)
    assert len(bins) == 2


class WordTokenizer:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [len(w) for w in text.split()] or [99]}


def test_loss_mask_covers_answers_newlines_and_eos_only():
    pcfg = {"image_tokens": 4, "image_token_id": -200}
    ids, mask = pack.tokenize_sample(
        [("What color?", "red"), ("How many?", "two")], WordTokenizer(), pcfg
    )
    # WordTokenizer: one id per word, [99] for "\n". Per turn: 4 prompt words
    # ("Question:", 2 question words, "Answer:"), 1 answer word, 1 newline.
    image, prompt, answer, newline, eos = [0] * 4, [0] * 4, [1], [1], [1]
    assert mask == image + prompt + answer + newline + prompt + answer + newline + eos
    assert ids[:4] == [-200] * 4 and ids[-1] == 0 and ids[9] == 99 and ids[15] == 99


def test_siglip_cut_drops_same_share_per_source():
    rows = [
        {"id": f"{s}{i}", "source": s, "siglip_cos": c, "injected": None, "sha256": None}
        for s, base in (("coco", 0.2), ("oi", 0.0))
        for i, c in enumerate(base + 0.01 * k for k in range(20))
    ]
    rows.append({"id": "t", "source": "track_a", "siglip_cos": None, "injected": None})
    scfg = {"siglip_cos_drop_fraction": 0.1, "skip_sources": ["track_a"]}
    kept, removed, summary = select.drop_low_siglip(rows, scfg)
    # 2 of 20 per source, the lowest ones, even though every "oi" row is below every "coco" row.
    assert sorted(r["id"] for r in removed) == ["coco0", "coco1", "oi0", "oi1"]
    assert summary["oi"]["dropped"] == 2 and len(kept) == 37


def test_conversations_split_each_group_evenly():
    qa = [[f"q{i}", "a", "vqav2"] for i in range(7)] + [["v1", "a", "visdial"], ["v2", "a", "visdial"]]
    convs = pack.conversations(qa, max_turns=5)
    assert [len(c) for c in convs] == [4, 3, 2]
    assert [q for q, _ in convs[2]] == ["v1", "v2"]


def test_caption_only_cut_keeps_rows_with_other_turns():
    rows = [
        {"id": f"p{i}", "source": "photos", "siglip_cos": 0.01 * i, "text": "a cap",
         "captions": ["a cap"], "qa": '[["q", "a", "g"]]' if i == 0 else "[]",
         "caption_tokens": 2, "injected": None, "sha256": None}
        for i in range(20)
    ]  # fmt: skip
    scfg = {"siglip_cos_drop_fraction": 0.1, "skip_sources": [], "siglip_cut_rows": "caption_only"}
    kept, removed, summary = select.drop_low_siglip(rows, scfg)
    # p0 and p1 are below the cut; p0 has a QA turn, so it stays without its caption.
    assert [r["id"] for r in removed] == ["p1"]
    p0 = next(r for r in kept if r["id"] == "p0")
    assert p0["text"] is None and p0["captions"] == [] and p0["caption_tokens"] is None
    assert summary["_caption_only"] == {"rows_kept_without_caption": 1, "caption_only_rows_dropped": 1}

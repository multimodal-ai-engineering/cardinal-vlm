"""Stages 1-8 end to end on 200 Track A rows plus injected bad rows.

CPU only, no network (sockets are blocked), under 60 seconds.
COCO is replaced by a tiny captions file written here, with no images.
SigLIP and the SmolLM2 tokenizer are replaced by tiny local fakes, so the
test needs no downloaded weights.
"""

import itertools
import json
import socket
import time
import zlib
from pathlib import Path

import lance
import numpy as np
import pytest

from pipeline import decontaminate, dedup, ingest, load, pack, score, select, validate
from pipeline.common import VARIANTS, load_config
from pipeline.lance_io import EMBEDDING_DIM, read_rows
from scripts import bench_load

# Made-up eval captions in COCO's format. The first two are injected into
# training by ingest (inject.eval_bait), so decontaminate must remove them.
FAKE_VAL = {
    "images": [{"id": 1}, {"id": 2}],
    "annotations": [
        {"image_id": 1, "caption": "A man riding a wave on top of a surfboard in the sea."},
        {"image_id": 2, "caption": "Two plates of food sit on a wooden table next to a window."},
        {"image_id": 2, "caption": "A table with breakfast food and a cup of coffee on it."},
    ],
    "licenses": [],
}

# Which stage must remove each kind of injected row.
EXPECTED_STAGE = {
    "corrupt": "validate",
    "too_small": "validate",
    "non_english": "validate",
    "exact_dup": "dedup",
    "near_dup": "dedup",
    "eval_exact": "decontaminate",
    "eval_caption": "decontaminate",
}


class FakeSiglip:
    """Embeds a 4x4 thumbnail with a fixed random projection; texts by a hash seed."""

    def __init__(self):
        self.projection = np.random.default_rng(0).normal(size=(48, EMBEDDING_DIM))

    def embed_images(self, images):
        pixels = [np.asarray(im.resize((4, 4)), dtype=np.float32).ravel() - 128 for im in images]
        return score.normalize(np.stack(pixels) @ self.projection)

    def embed_texts(self, texts):
        rngs = [np.random.default_rng(zlib.crc32(t.encode())) for t in texts]
        return score.normalize(np.stack([r.normal(size=EMBEDDING_DIM) for r in rngs]))


class FakeTokenizer:
    """Word-level: one id per word or punctuation mark. Same call shape as transformers."""

    eos_token_id = 0
    pad_token_id = None

    def __call__(self, text, add_special_tokens=False):
        import re

        words = re.findall(r"\w+|[^\w\s]|\n", text)
        return {"input_ids": [zlib.crc32(w.encode()) % 1000 + 1 for w in words]}


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("pipeline smoke test tried to open a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def cfg(tmp_path):
    val_path = tmp_path / "captions_val2017.json"
    val_path.write_text(json.dumps(FAKE_VAL))
    cfg = load_config("configs/pipeline.yaml")
    cfg["dataset_uri"] = str(tmp_path / "smoke.lance")
    cfg["images_uri"] = str(tmp_path / "images.lance")
    cfg["eval_manifest_uri"] = str(tmp_path / "eval_manifest.lance")
    cfg["runs_dir"] = str(tmp_path / "runs")
    cfg["coco"]["val_captions"] = str(val_path)
    cfg["coco"]["train_captions"] = None  # never read: coco_sample is 0
    cfg["ingest"].update(track_a_count=200, coco_sample=0)
    cfg["decontaminate"].update(track_a_eval_scenes=100, coco_val_images=0)
    cfg["pack"]["packed_uri"] = str(tmp_path / "packed.lance")
    cfg["load"].update(bench_export_dir=str(tmp_path / "bench"), bench_repeats=1)
    return cfg


def removed_ids(cfg, stage):
    path = f"{cfg['runs_dir']}/{stage}/removed.jsonl"
    return [json.loads(line) for line in open(path)]


def test_stages_1_to_8(cfg, no_network):
    start = time.time()
    stats = {
        "ingest": ingest.run(cfg),
        "validate": validate.run(cfg),
        "dedup": dedup.run(cfg),
        "decontaminate": decontaminate.run(cfg),
        "score": score.run(cfg, embedder=FakeSiglip()),
        "select": select.run(cfg),
        "pack": pack.run(cfg, tokenizer=FakeTokenizer()),
        "load": load.run(cfg),
    }
    bench = bench_load.run(cfg)
    assert time.time() - start < 60

    # Stages 1-6 form a chain: each reads the version the previous one wrote.
    order = list(stats)
    for prev, stage in itertools.pairwise(order[:6]):
        assert stats[stage]["input_version"] == stats[prev]["output_version"]
        assert stats[stage]["rows_in"] == stats[prev]["rows_out"]
    for stage in ["validate", "dedup", "decontaminate"]:
        assert stats[stage]["rows_out"] < stats[stage]["rows_in"], stage
    # Pack reads every variant; load reads the packed tag of one.
    assert stats["pack"]["input_version"] == stats["select"]["output_version"]
    assert stats["load"]["input_version"] == stats["pack"]["output_version"]
    assert stats["load"]["rows_out"] == stats["pack"]["rows_out"] > 0

    # Every injected row is removed, by the stage meant to catch it.
    for stage in order[1:4]:
        for r in removed_ids(cfg, stage):
            if r["injected"]:
                assert EXPECTED_STAGE[r["injected"]] == stage, r
    final, _ = read_rows(cfg["dataset_uri"], "decontaminated")
    assert [r["id"] for r in final if r["injected"]] == []
    injected_total = sum(stats["ingest"]["injected"].values())
    injected_removed = sum(sum(s["injected_removed"].values()) for s in stats.values())
    assert injected_removed == injected_total

    # Specific reasons fire.
    assert stats["validate"]["removed_by_reason"]["corrupt"] == 1
    assert stats["dedup"]["removed_by_reason"]["near_phash"] >= 3
    assert stats["decontaminate"]["removed_by_reason"]["eval_sha256"] >= 2
    assert stats["decontaminate"]["removed_by_reason"]["eval_caption_ngram"] == 2
    assert stats["decontaminate"]["coco_train_val_id_overlap"] == 0

    # Score: Track A skips SigLIP; everything else gets an embedding.
    scored, _ = read_rows(cfg["dataset_uri"], "scored")
    for r in scored:
        assert (r["siglip_cos"] is None) == (r["source"] == "track_a"), r["id"]
        assert r["caption_tokens"] > 0 and r["sharpness"] is not None

    # Select: four variants, each a subset of the one before (after v_raw).
    sizes = [stats["select"]["variants"][v]["rows"] for v in VARIANTS]
    assert sizes[1] >= sizes[2] >= sizes[3] > 0
    assert sizes[0] >= sizes[1]

    # Pack: fixed length, loss only on answers, every variant packed.
    packed = lance.dataset(cfg["pack"]["packed_uri"], version="packed_v_dedup_filter_mix")
    row = packed.take([0]).to_pylist()[0]
    assert len(row["input_ids"]) == len(row["loss_mask"]) == cfg["pack"]["seq_len"]
    ids, mask = np.array(row["input_ids"]), np.array(row["loss_mask"])
    assert mask[ids == cfg["pack"]["image_token_id"]].sum() == 0
    assert 0 < mask.sum() < row["n_tokens"]
    assert {f"packed_{v}" for v in VARIANTS} <= set(lance.dataset(packed.uri).tags.list())

    # Both loaders read the same rows.
    assert bench["lance"]["rows_per_epoch"] == bench["image_folder_jsonl"]["rows_per_epoch"]

    # Image bytes are stored once: one row per sha256 in the images table, and
    # no stage version or variant carries an image column.
    images = lance.dataset(cfg["images_uri"], version="images")
    keys = images.to_table(columns=["sha256"])["sha256"].to_pylist()
    assert len(keys) == len(set(keys)) == stats["ingest"]["images_written"]
    assert stats["ingest"]["image_repeats_not_stored"] >= cfg["inject"]["exact_dups"]
    for tag in ["raw", "validated", "deduped", "decontaminated", "scored", *VARIANTS]:
        version = lance.dataset(cfg["dataset_uri"], version=tag)
        assert "image" not in version.schema.names, tag
        assert set(version.to_table(columns=["sha256"])["sha256"].to_pylist()) <= set(keys)

    # Old versions stay readable through their tags; artifacts are written.
    ds = lance.dataset(cfg["dataset_uri"])
    assert {"raw", "validated", "deduped", "decontaminated", "scored", *VARIANTS} <= set(
        ds.tags.list()
    )
    assert (
        lance.dataset(cfg["dataset_uri"], version="raw").count_rows() == stats["ingest"]["rows_out"]
    )
    for stage in order:
        stage_dir = Path(cfg["runs_dir"]) / stage
        assert (stage_dir / "stats.json").exists()
        assert (stage_dir / "removed.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (Path(cfg["runs_dir"]) / "load" / "bench.json").exists()


def test_rerun_reads_tagged_input(cfg):
    # Re-running one stage must read its tagged input, not the latest version.
    ingest.run(cfg)
    first = validate.run(cfg)
    dedup.run(cfg)
    again = validate.run(cfg)
    assert again["rows_in"] == first["rows_in"]
    assert again["rows_out"] == first["rows_out"]

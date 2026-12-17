"""Track A training: tokenizer, scene keys, schedule, and a CPU smoke run.

The smoke run builds 200 scenes through pipeline stages 1-8 (the Lance path),
trains the configs/track_a.yaml model for 20 steps on CPU, evaluates it on 20
held-out scenes, and checks the run folder. No network (sockets are blocked),
under 60 seconds.
"""

import json
import socket
import time

import numpy as np
import pytest

from eval import track_a_eval
from pipeline.common import load_config
from track_a import data
from track_a.scenes import EVAL_SEED_OFFSET, layout_key, make_scene
from track_a.tokenizer import SceneTokenizer
from train import train

SEEDS = range(500)


def test_tokenizer_round_trips_scene_text():
    tok = SceneTokenizer()
    for seed in SEEDS:
        scene = make_scene(seed)
        texts = [scene.caption] + [q for q, _ in scene.qa]
        for text in texts:
            assert tok.decode(tok.encode(text)) == text
        for _, answer in scene.qa:
            # eval scores the first generated token, so every answer must be one token
            assert len(tok.encode(f" {answer}")) == 1, answer


def test_tokenizer_rejects_unknown_words():
    with pytest.raises(ValueError, match="not in the Track A vocabulary"):
        SceneTokenizer().encode("a red hexagon")


def test_layout_key_is_the_scene():
    # Same key -> same pixels; and the key lists exactly the scene's objects.
    by_key = {}
    for seed in range(3000):
        by_key.setdefault(layout_key(seed), []).append(seed)
    collisions = [seeds for seeds in by_key.values() if len(seeds) > 1]
    assert collisions, "small scenes repeat, so some keys must collide"
    for a, b, *_ in collisions[:20]:
        assert np.array_equal(np.asarray(make_scene(a).image), np.asarray(make_scene(b).image))
    scene = make_scene(7)
    assert layout_key(7).count("@") == len(scene.objects) + (scene.glyph is not None)


def test_lr_warmup_then_cosine():
    tcfg = {"lr": 1e-3, "min_lr": 1e-4, "warmup_steps": 10, "steps": 110}
    assert train.lr_at(0, tcfg) == pytest.approx(1e-4)
    assert train.lr_at(9, tcfg) == pytest.approx(1e-3)
    assert train.lr_at(60, tcfg) == pytest.approx((1e-3 + 1e-4) / 2)
    assert train.lr_at(110, tcfg) == pytest.approx(1e-4)


def test_question_types_and_failures():
    assert track_a_eval.question_type("How many circles are there?") == "counting"
    assert track_a_eval.question_type("Is the red circle above the blue square?") == "position"
    assert track_a_eval.question_type("What letter is shown?") == "glyph"
    assert track_a_eval.failure_type("How many shapes are there?", "4", "3") == "over by 1"
    assert (
        track_a_eval.failure_type("Is there a letter in the image?", "no", "yes")
        == "missed the letter"
    )
    assert track_a_eval.failure_type("What color is the circle?", "red", "red") == "correct"


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("Track A smoke test tried to open a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config("configs/track_a.yaml")
    lance_dir = tmp_path / "lance"
    cfg["dataset_uri"] = str(lance_dir / "scenes.lance")
    cfg["images_uri"] = str(lance_dir / "images.lance")
    cfg["eval_manifest_uri"] = str(lance_dir / "eval_manifest.lance")
    cfg["pack"]["packed_uri"] = str(lance_dir / "packed.lance")
    cfg["runs_dir"] = str(tmp_path / "pipeline_runs")
    cfg["runs_root"] = str(tmp_path / "runs")
    cfg["run_name"] = "track_a_smoke"
    cfg["ingest"]["track_a_count"] = 200
    cfg["decontaminate"]["track_a_eval_scenes"] = 20
    cfg["load"]["bench_export_dir"] = str(tmp_path / "bench")
    cfg["train"].update(device="cpu", steps=20, batch_size=4, warmup_steps=5, log_every=5)
    cfg["eval"].update(scenes=20, batch_size=64, caption_scenes=4, grid_per_group=4)
    return cfg


def test_train_track_a_smoke(cfg, no_network):
    start = time.time()
    stats = data.run(cfg)
    assert stats["decontaminate"]["removed_by_reason"].get("eval_sha256", 0) >= 2  # injected
    assert stats["pack"]["rows_out"] > 0

    run_dir = train.train(cfg, run_id="smoke")
    report = track_a_eval.evaluate(run_dir, device_name="cpu")
    elapsed = time.time() - start
    assert elapsed < 60, f"smoke run took {elapsed:.0f} s"

    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["packed_tag"] == "packed_v_dedup_filter_mix" and meta["device"] == "cpu"
    assert {"commit", "git_dirty", "seed", "train_seconds"} <= set(meta)
    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == [5, 10, 15, 20]
    assert {"loss", "lr", "tokens_per_s", "wall_s"} <= set(records[0])
    assert records[-1]["loss"] < records[0]["loss"]
    assert (run_dir / "checkpoint.pt").exists()

    assert report["eval_seeds"] == [EVAL_SEED_OFFSET, EVAL_SEED_OFFSET + 19]
    assert set(report["by_type"]) <= set(track_a_eval.QUESTION_TYPES)
    assert sum(r["n"] for r in report["by_type"].values()) == report["questions"]
    assert (run_dir / "eval.json").exists()
    assert (run_dir / "eval_grid.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

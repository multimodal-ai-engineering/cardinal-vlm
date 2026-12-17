import json

import pytest

from scripts import results


def test_table_uses_latest_full_eval_and_marks_dirty(tmp_path):
    log = tmp_path / "evals.jsonl"
    rows = [
        {"run_id": "track_b_stage3-20261202-102534-s0", "task": "textvqa", "limit": None,
         "textvqa_accuracy": 0.10, "commit": "aaaaaaa1", "git_dirty": False},
        {"run_id": "track_b_stage3-20261202-102534-s0", "task": "textvqa", "limit": 50,
         "textvqa_accuracy": 0.99, "commit": "bbbbbbb2", "git_dirty": False},
        {"run_id": "track_b_stage3-20261202-102534-s0", "task": "textvqa", "limit": None,
         "textvqa_accuracy": 0.159, "commit": "ccccccc3-dirty", "git_dirty": True},
    ]  # fmt: skip
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    table = results.table(results.latest_evals([log]))
    assert "| TextVQA | 15.9 |" in table  # the limited smoke row is ignored
    assert "ccccccc*" in table
    assert "Cardinal stage 2" not in table  # runs without evals are left out


def test_replace_block_keeps_surrounding_text():
    text = "intro\n<!-- release:start -->\nold\n<!-- release:end -->\noutro\n"
    assert results.replace_block(text, "release", "new") == \
        "intro\n<!-- release:start -->\nnew\n<!-- release:end -->\noutro\n"
    assert results.replace_block("no markers", "release", "new") == "no markers"


def test_stages_sum_every_segment_of_a_resumed_run_and_skip_its_evals(tmp_path, monkeypatch):
    rid = "track_b_v031_stage3b-20261207-204435-s0"
    rows = [(f"{rid} (partial)", 7.69), (f"{rid} (resumed)", 1.745), (f"{rid} eval_textvqa", 0.05)]
    for _, stage_rid, _ in results.STAGES:
        (tmp_path / stage_rid).mkdir()
        (tmp_path / stage_rid / "meta.json").write_text(
            json.dumps({"steps": 18667, "packed_rows": 149335, "params": 460974144}))
    hours = results.stage_hours(rows)
    assert hours[rid] == 9.435
    table = results.stages_table(hours, runs_dir=tmp_path)
    assert "| 3b | " in table and "| 18,667 | 149,335 | 9.4 |" in table and "$" not in table
    assert "Parameters: 461.0M" in table


def test_release_counts_evals_ahead_of_the_first_baseline():
    ours, base = results.RELEASE[1], results.BASELINES[0][1]
    evals = {(ours, "textvqa"): {"textvqa_accuracy": 0.35}, (base, "textvqa"): {"textvqa_accuracy": 0.40},
             (ours, "chartqa"): {"chartqa_relaxed_accuracy": 0.28},
             (base, "chartqa"): {"chartqa_relaxed_accuracy": 0.22}}  # fmt: skip
    assert "ahead of SmolVLM-256M on 1 of 2 evals" in results.release_table(evals)

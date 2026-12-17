"""Stage-3 merge: documents + replay sample -> one table and one images table."""

import json

import lance
import yaml

from pipeline import merge3
from pipeline.lance_io import SCORED_SCHEMA, ImageStore, write_images, write_rows


def part(tmp_path, name, source, n, embedding):
    rows = [
        {"id": f"{source}/{i}", "source": source, "sha256": f"{name}{i}", "width": 64,
         "height": 32, "qa": json.dumps([["q?", "a", source]]), "license": "x", "url": "u",
         "image": f"bytes-{name}{i}".encode(), "embedding": embedding}
        for i in range(n)
    ]  # fmt: skip
    write_images(rows, str(tmp_path / f"{name}_images.lance"))
    write_rows(rows, str(tmp_path / f"{name}.lance"), "tagged", schema=SCORED_SCHEMA)
    cfg = {"dataset_uri": str(tmp_path / f"{name}.lance"),
           "images_uri": str(tmp_path / f"{name}_images.lance")}  # fmt: skip
    (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(cfg))


def test_merge_docs_and_replay(tmp_path):
    part(tmp_path, "docs", "s3_doclaynet", 3, None)
    part(tmp_path, "stage2", "doclaynet", 10, [0.0] * 768)
    cfg = {
        "dataset_uri": str(tmp_path / "stage3.lance"),
        "images_uri": str(tmp_path / "images.lance"),
        "runs_dir": str(tmp_path / "runs"),
        "seed": 0,
        "merge": {
            "variant": "v_stage3_mix",
            "docs": {"config": "docs.yaml", "tag": "tagged"},
            "replay": {"config": "stage2.yaml", "tag": "tagged", "rows": 4},
            "text_only": [],
        },
    }
    stats = merge3.run(cfg, configs_dir=str(tmp_path))
    assert stats["rows_out"] == 7 and stats["images_written"] == 7
    ds = lance.dataset(cfg["dataset_uri"], version="v_stage3_mix")
    rows = ds.to_table().to_pylist()
    assert all(r["embedding"] is None for r in rows)
    store = ImageStore(cfg["images_uri"])
    assert store.get([rows[0]["sha256"]]) == [b"bytes-docs0"]


def test_text_only_rows_are_decontaminated_against_arc(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from pipeline.catalog import write_catalog
    from pipeline.lance_io import write_plain_table

    part(tmp_path, "docs", "s3_doclaynet", 2, None)
    part(tmp_path, "stage2", "doclaynet", 3, None)
    arc_q = "Which of the following is the best way to measure the mass of a small rock sample in class?"
    arc = tmp_path / "arc.parquet"
    pq.write_table(pa.table({"question": [arc_q],
                             "choices": [{"text": ["a balance"], "label": ["A"]}]}), arc)  # fmt: skip
    write_plain_table(pa.table({"text": ["What color is the bus in the photo today?"]}),
                      str(tmp_path / "texts.lance"))  # fmt: skip
    text_rows = [
        {"id": "dolly/0", "source": "dolly", "sha256": None,
         "qa": json.dumps([[arc_q, "a balance", "dolly"], ["Name a fruit.", "Apple.", "dolly"]])},
        {"id": "dolly/1", "source": "dolly", "sha256": None,
         "qa": json.dumps([["Say hi.", "Hi.", "dolly"]])},
    ]  # fmt: skip
    write_catalog(text_rows, str(tmp_path / "text.parquet"))
    cfg = {
        "dataset_uri": str(tmp_path / "stage3.lance"),
        "images_uri": str(tmp_path / "images.lance"),
        "runs_dir": str(tmp_path / "runs"),
        "seed": 0,
        "merge": {
            "variant": "v_stage3_mix",
            "docs": {"config": "docs.yaml", "tag": "tagged"},
            "replay": {"config": "stage2.yaml", "tag": "tagged", "rows": 3},
            "text_only": [str(tmp_path / "text.parquet")],
            "text_only_decontaminate": {
                "eval_texts_uri": str(tmp_path / "texts.lance"),
                "arc_parquet": [str(arc)],
                "ngram": 13,
            },
        },
    }
    stats = merge3.run(cfg, configs_dir=str(tmp_path))
    assert stats["input"]["text_only"]["rows"] == 2
    assert stats["input"]["text_only"]["rows_with_turns_dropped"] == 1
    rows = lance.dataset(cfg["dataset_uri"], version="v_stage3_mix").to_table().to_pylist()
    dolly0 = next(r for r in rows if r["id"] == "dolly/0")
    assert json.loads(dolly0["qa"]) == [["Name a fruit.", "Apple.", "dolly"]]


def test_multiple_choice_formats_and_letter_balance():
    from collections import Counter

    from pipeline import mcq3

    turns = [["How many cubes are there?", "3", "cauldron_clevr"],
             ["What color is the bus?", "red", "vqav2"],
             ["Is it raining?", "No.", "vqav2"]]  # fmt: skip
    rows = [{"id": f"coco/{i}", "source": "coco_train2017", "sha256": f"s{i}", "qa": json.dumps(
        [[q, "blue" if "color" in q and i % 2 else a, g] for q, a, g in turns])}
        for i in range(400)]  # fmt: skip
    cfg = {"max_answer_words": 3, "quotas": {"vqav2": 300, "cauldron_clevr": 100}}
    out, stats = mcq3.build(rows, cfg, seed=0)
    assert stats["rows"] == 400 and len({r["id"] for r in out}) == 400
    for r in out:
        prompt, answer, _ = json.loads(r["qa"])[0]
        if answer.startswith("("):
            assert " Select from the following choices.\n(A) " in prompt
            assert f"\n{answer} " in prompt
        else:
            assert prompt.endswith(mcq3.MMBENCH_SUFFIX) and f"\n{answer}. " in prompt
    two = Counter(
        mcq3.correct_letter(r) for r in out if len(json.loads(r["qa"])[0][0].split("\n")) <= 4
    )
    assert abs(two["A"] - two["B"]) < 0.25 * (two["A"] + two["B"])


def test_clean_text_only_keeps_rows_without_turns():
    from pipeline import merge3

    rows = [{"id": "a", "qa": "[]"}, {"id": "b", "qa": '[["what is it?", "a cat"]]'}]
    kept, removed = merge3.clean_text_only(rows, set(), 13)
    assert [r["id"] for r in kept] == ["a", "b"] and removed == []

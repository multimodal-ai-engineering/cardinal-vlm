"""Text-only builders: OASST2 top path, HelpSteer2 turns, GSM8K answers."""

import json

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import text_only


def message(mid, parent, role, text, rank=None, lang="en"):
    return {"message_id": mid, "parent_id": parent, "role": role, "text": text, "rank": rank,
            "lang": lang, "deleted": False, "review_result": True, "synthetic": False}  # fmt: skip


def test_oasst2_follows_top_ranked_path(tmp_path):
    rows = [
        message("r", None, "prompter", "Hi?"),
        message("a1", "r", "assistant", "worse", rank=1),
        message("a0", "r", "assistant", "best", rank=0),
        message("p", "a0", "prompter", "More?"),
        message("b", "p", "assistant", "Sure."),
        message("x", None, "prompter", "Hola", lang="es"),
    ]
    path = tmp_path / "o.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert text_only.oasst2([str(path)]) == [[["Hi?", "best"], ["More?", "Sure."]]]


def test_helpsteer_multi_turn_prompt():
    prompt = "Q1\n<extra_id_1>Assistant\nA1\n<extra_id_1>User\nQ2"
    assert text_only.helpsteer_turns(prompt, "A2") == [["Q1", "A1"], ["Q2", "A2"]]


def test_gsm8k_answer_format(tmp_path):
    path = tmp_path / "g.parquet"
    answer = "She has 48/2 = <<48/2=24>>24 left.\n#### 24"
    pq.write_table(pa.table({"question": ["How many?"], "answer": [answer]}), path)
    spec = {"name": "text_gsm8k", "kind": "gsm8k", "license": "MIT", "repo": "r", "revision": "v"}
    stats = text_only.build(spec, [str(path)], str(tmp_path / "out.parquet"))
    out = pq.read_table(tmp_path / "out.parquet").to_pylist()
    assert stats["rows"] == 1 and out[0]["sha256"] is None
    assert json.loads(out[0]["qa"])[0][1] == "She has 48/2 = 24 left.\nThe answer is 24."

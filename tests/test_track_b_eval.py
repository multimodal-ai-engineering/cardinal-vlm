"""Track B eval scoring: answer normalization, VQA and ChartQA metrics, option
letters, and batched greedy decoding on a tiny random model. No network."""

import torch

from eval import track_b_eval as ev
from model.lm import LMConfig
from model.vision import VisionConfig
from model.vlm import VLM


def test_vqa_accuracy_counts_humans_after_normalization():
    answers = ["Two", "2", "two", "3", "2", "2", "two", "two", "2", "2"]
    assert ev.vqa_accuracy("2", answers) == 1.0
    assert ev.vqa_accuracy("three", answers) == 1 / 3
    assert ev.vqa_accuracy("a dog.", ["dog"] * 2 + ["cat"] * 8) == 2 / 3


def test_relaxed_match_allows_five_percent_on_numbers_only():
    assert ev.relaxed_match("10.4", "10")
    assert not ev.relaxed_match("10.6", "10")
    assert ev.relaxed_match("Yes", "yes")
    assert not ev.relaxed_match("no", "yes")
    assert ev.relaxed_match("0", "0")


def test_letter_tokens_are_distinct_after_each_prefix():
    tok = ev.pack.load_tokenizer()
    for prefix in (" (", ""):
        ids = [ev.letter_token(tok, x, prefix) for x in "ABCD"]
        assert len(set(ids)) == 4


class FakeTokenizer:
    eos_token_id = 0
    pad_token_id = 0


def test_generate_matches_unbatched_greedy(monkeypatch):
    # Right padding must not change any row's answer: the batch and the
    # one-at-a-time result agree.
    torch.manual_seed(0)
    vision = VisionConfig(image_size=32, patch_size=8, hidden_size=32, num_layers=1,
                          num_heads=2, mlp_size=64)  # fmt: skip
    lm = LMConfig(vocab_size=50, hidden_size=24, num_layers=2, num_heads=4, num_kv_heads=2,
                  mlp_size=48)  # fmt: skip
    model = VLM(vision, lm).eval()
    cfg = {"pack": {"image_tokens": 4, "image_token_id": -200}, "load": {"image_size": 32}}
    prompts = {"q1": [5, 6], "q2": [7, 8, 9, 10, 11]}
    monkeypatch.setattr(ev.pack, "encode", lambda tok, text: prompts.get(text, [49]))
    monkeypatch.setattr(ev, "prompt_ids", lambda tok, q, cfg: [-200] * 4 + prompts[q])
    monkeypatch.setattr(ev, "pixels", lambda data, cfg: torch.full((3, 32, 32), data))
    tok = FakeTokenizer()
    tok.decode = lambda ids: " ".join(map(str, ids))
    items = [{"question": "q1", "image": 0.1}, {"question": "q2", "image": -0.3}]
    batch = ev.generate(model, tok, cfg, torch.device("cpu"), items, max_new=5)
    single = [ev.generate(model, tok, cfg, torch.device("cpu"), [it], max_new=5)[0] for it in items]
    assert batch == single

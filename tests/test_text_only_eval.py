"""Text-only eval: log-likelihood scoring on a tiny random LM. No network, no ARC files."""

import torch

from eval import text_only_eval as ev
from model.lm import LanguageModel, LMConfig

TINY_LM = LMConfig(
    vocab_size=50, hidden_size=24, num_layers=2, num_heads=4, num_kv_heads=2, mlp_size=48
)


class CharTokenizer:
    """One token per character (ids 1..49), so lengths are easy to reason about."""

    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1 + ord(c) % 49 for c in text]}


def tiny_lm():
    torch.manual_seed(0)
    return LanguageModel(TINY_LM).eval()


def test_batched_logprobs_match_one_at_a_time():
    # Right padding must not change any row's score.
    lm, cpu = tiny_lm(), torch.device("cpu")
    pairs = [([3, 4, 5], [6]), ([7, 8], [9, 10, 11]), ([12], [13, 14])]
    batched = ev.continuation_logprobs(lm, pairs, 0, cpu)
    single = [ev.continuation_logprobs(lm, [p], 0, cpu)[0] for p in pairs]
    assert torch.allclose(torch.tensor(batched), torch.tensor(single), atol=1e-5)


def test_logprob_is_sum_over_continuation_tokens():
    lm, cpu = tiny_lm(), torch.device("cpu")
    ctx, cont = [3, 4, 5], [6, 7]
    with torch.no_grad():
        logprobs = lm(input_ids=torch.tensor([ctx + cont])).log_softmax(-1)[0]
    expected = float(logprobs[2, 6] + logprobs[3, 7])  # position t predicts token t + 1
    assert abs(ev.continuation_logprobs(lm, [(ctx, cont)], 0, cpu)[0] - expected) < 1e-5


def test_metrics_per_set_and_mean(monkeypatch):
    questions = [
        {"id": "q1", "question": "Which?", "options": ["red", "a long blue option"],
         "labels": ["A", "B"], "gold": 0},
        {"id": "q2", "question": "Pick one", "options": ["x", "y", "z", "w"],
         "labels": ["1", "2", "3", "4"], "gold": 3},
    ]  # fmt: skip
    monkeypatch.setattr(ev, "load_questions", lambda name, limit: questions[:limit])

    metrics, preds = ev.evaluate_lm(tiny_lm(), CharTokenizer(), torch.device("cpu"), limit=2)

    assert metrics["arc_easy_questions"] == metrics["arc_challenge_questions"] == 2
    for name in ("arc_easy", "arc_challenge"):
        assert metrics[f"{name}_acc"] == sum(p["correct"] for p in preds if p["set"] == name) / 2
    assert (
        metrics["arc_mean_acc_norm"]
        == (metrics["arc_easy_acc_norm"] + metrics["arc_challenge_acc_norm"]) / 2
    )
    assert all(len(p["logprobs"]) == len(q["options"]) for p, q in zip(preds, questions * 2))
    assert preds[1]["reference"] == "4"


def test_acc_norm_divides_by_option_length(monkeypatch):
    # Two options with the same summed log-prob: acc_norm prefers the longer one.
    q = {"id": "q", "question": "?", "options": ["ab", "abcd"], "labels": ["A", "B"], "gold": 1}
    monkeypatch.setattr(ev, "continuation_logprobs", lambda lm, pairs, pad, dev: [-4.0, -4.0])
    pred = ev.score_questions(None, CharTokenizer(), torch.device("cpu"), [q])[0]
    assert pred["correct_norm"] and pred["prediction"] == "B"

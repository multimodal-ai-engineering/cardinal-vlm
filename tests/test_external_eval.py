"""External-model eval adapter (eval/external_eval.py) on a tiny random Idefics3
model with our cached SmolLM2 tokenizer. No weights are downloaded.

What is checked: padding never changes an answer (left padding for
generation, right padding for letter read-out, right padding for ARC), the
multiple-choice cue ends the prompt as documented, and the prompt helpers."""

import io

import pytest
import torch
from PIL import Image
from transformers import (
    Idefics3Config,
    Idefics3ForConditionalGeneration,
    Idefics3ImageProcessorPil,
    Idefics3Processor,
)

from eval import external_eval as xe
from eval import text_only_eval
from pipeline import pack

# The chat template in chat_template.json of both SmolVLM repos at the pinned revisions.
SMOLVLM_CHAT_TEMPLATE = (
    "<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}"
    "{% if message['content'] is string %}{{': ' + message['content']}}{% else %}"
    "{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}"
    "{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}"
    "{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}{% endif %}"
    "<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}"
)


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    tok = pack.load_tokenizer()
    tok.add_special_tokens({"additional_special_tokens": ["<global-img>"]})
    tok.pad_token = "<|im_end|>"  # SmolVLM's pad token (id 2); base SmolLM2 has none
    images = Idefics3ImageProcessorPil(
        do_image_splitting=False, size={"longest_edge": 32}, max_image_size={"longest_edge": 32}
    )
    # (32 / 8)^2 patches, pixel-shuffled by 2 x 2: 4 image tokens per view.
    processor = Idefics3Processor(images, tok, image_seq_len=4, chat_template=SMOLVLM_CHAT_TEMPLATE)
    config = Idefics3Config(
        vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                       "num_attention_heads": 2, "image_size": 32, "patch_size": 8},
        text_config={"model_type": "llama", "vocab_size": len(tok), "hidden_size": 32,
                     "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
                     "num_key_value_heads": 2, "pad_token_id": tok.pad_token_id},
        scale_factor=2,
        image_token_id=tok.convert_tokens_to_ids("<image>"),
    )  # fmt: skip
    model = Idefics3ForConditionalGeneration(config).eval()
    return xe.External("tiny", model, processor, torch.device("cpu"), workers=0)


def png(size: tuple[int, int], shade: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (shade, 255 - shade, 128)).save(buffer, "PNG")
    return buffer.getvalue()


ITEMS = [
    {"text": "What is the total?", "image": png((40, 30), 10), "letters": list("AB")},
    {"text": "A much longer question about the colours in this picture?",
     "image": png((20, 60), 200), "letters": list("ABCD")},
    {"text": "Count them.", "image": png((64, 64), 90), "letters": list("ABC")},
]  # fmt: skip


def test_generate_batched_matches_one_at_a_time(tiny):
    batch = xe.generate(tiny, ITEMS, max_new=6)
    single = [xe.generate(tiny, [it], max_new=6)[0] for it in ITEMS]
    assert batch == single


@pytest.mark.parametrize("prefix", [" (", ""])
def test_pick_letters_batched_matches_one_at_a_time(tiny, prefix):
    batch = xe.pick_letters(tiny, ITEMS, prefix)
    single = [xe.pick_letters(tiny, [it], prefix)[0] for it in ITEMS]
    assert batch == single
    assert all(x in it["letters"] for x, it in zip(batch, ITEMS, strict=True))


def test_letter_is_read_after_answer_cue(tiny):
    inputs = xe.Collate(tiny.processor, "right", xe.ANSWER_CUE + " (")(ITEMS[:1])
    text = tiny.tokenizer.decode(inputs["input_ids"][0])
    assert text.startswith("<|im_start|>User:")
    assert text.endswith("What is the total?<end_of_utterance>\nAssistant: Answer: (")


def test_arc_scoring_is_unchanged_by_batch_padding(tiny):
    questions = [
        {"id": "q1", "question": "Which is hot?", "options": ["ice", "the sun"],
         "labels": ["A", "B"], "gold": 1},
        {"id": "q2", "question": "What do plants need to grow well indoors?",
         "options": ["light", "sand", "a very long answer about nothing", "salt"],
         "labels": ["A", "B", "C", "D"], "gold": 0},
    ]  # fmt: skip
    lm = xe.TextOnlyLM(tiny.model)
    batch = text_only_eval.score_questions(lm, tiny.tokenizer, tiny.device, questions)
    single = [text_only_eval.score_questions(lm, tiny.tokenizer, tiny.device, [q])[0]
              for q in questions]  # fmt: skip
    for b, s in zip(batch, single, strict=True):
        assert b["prediction"] == s["prediction"]
        assert b["logprobs"] == pytest.approx(s["logprobs"], abs=1e-3)


def test_prompt_helpers():
    assert xe.short_answer_text("Q?", plain=True) == "Q?"
    assert xe.short_answer_text("Q?", plain=False) == f"Q?\n{xe.SHORT_ANSWER}"
    assert xe.caption_text(plain=True) == "Describe the image."
    assert xe.first_line("  10.34\nmore text") == "10.34"
    assert xe.run_id("smolvlm-256m", plain=False) == "ext_smolvlm-256m"
    assert xe.run_id("smolvlm-500m", plain=True) == "ext_smolvlm-500m-plain"
    for spec in xe.EXTERNAL.values():
        assert len(spec["revision"]) == 40  # a commit hash, not a branch

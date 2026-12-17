"""Word-level tokenizer for Track A: one id per word of the scene vocabulary.

Why words, not characters or BPE:
- Track A text comes from a few templates in track_a/scenes.py, so the full
  vocabulary is known in advance: about 90 words and punctuation marks.
- Characters would make every sample about 4x longer. On the M3 the model
  trains at roughly 10k tokens per second, so sequence length is the budget.
- BPE trained on a closed vocabulary of ~90 words ends up with one token per
  word anyway, after a training step we would have to write and explain.
- Every answer ("3", "red", "yes", "Q") is one token, so eval can score the
  first generated token.

A word outside the vocabulary raises an error. Track A text is generated,
so an unknown word means the templates changed and this list must change too.

The call shape matches a transformers tokenizer as pipeline/pack.py uses it:
`tokenizer(text, add_special_tokens=False)["input_ids"]`, `eos_token_id`
and `pad_token_id`.
"""

import re

from track_a.scenes import COL_NAMES, COLORS, LETTERS, ROW_NAMES, SHAPES

PAD = "<pad>"
EOS = "<eos>"

# Words of the fixed text in scenes.py (captions, questions) and pack.py
# ("Question:", "Answer:", the caption prompt).
TEMPLATE_WORDS = [
    "Question", "Answer", "Describe", "the", "image",
    "A", "a", "at", "and", "letter", "center",
    "How", "many", "shapes", "are", "there",
    "Is", "in", "What", "shown", "color", "is", "shape", "object",
    "left", "of", "above", "yes", "no",
]  # fmt: skip
PUNCTUATION = [",", ".", "?", ":", "\n"]

# A newline is its own token: it ends every turn. Other whitespace is dropped.
TOKEN_PATTERN = re.compile(r"\n|[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def build_vocab() -> list[str]:
    words = (
        [PAD, EOS]
        + TEMPLATE_WORDS
        + SHAPES
        + [f"{s}s" for s in SHAPES]  # "How many circles are there?"
        + list(COLORS)
        + ROW_NAMES
        + COL_NAMES
        + [str(n) for n in range(10)]
        + list(LETTERS)
        + PUNCTUATION
    )
    return list(dict.fromkeys(words))  # drop repeats ("A", "left", "middle"), keep order


class SceneTokenizer:
    def __init__(self, vocab: list[str] | None = None):
        self.vocab = vocab or build_vocab()
        self.ids = {word: i for i, word in enumerate(self.vocab)}
        self.pad_token_id = self.ids[PAD]
        self.eos_token_id = self.ids[EOS]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        out = []
        for word in TOKEN_PATTERN.findall(text):
            if word not in self.ids:
                raise ValueError(f"{word!r} is not in the Track A vocabulary (text: {text!r})")
            out.append(self.ids[word])
        return out

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": self.encode(text)}

    def decode(self, ids: list[int]) -> str:
        """Join words with spaces; no space before punctuation or around newlines."""
        text = ""
        for i in ids:
            word = self.vocab[i]
            if word in (PAD, EOS):
                continue
            glue = word in PUNCTUATION or text == "" or text.endswith("\n")
            text += word if glue else " " + word
        return text

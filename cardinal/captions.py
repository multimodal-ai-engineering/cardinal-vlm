"""Captions for picked shots and titles for chapters, behind one small interface.

    captioner.caption(shot, image) -> str              one literal line for one shot
    captioner.chapter_title(shots, captions) -> str    a short literal title for an act

Two captioners:
- TrackBCaptioner: our Track B model, when its checkpoint is in the local model
  folder (<data root>/models/track-b, see doc_model.py).
- ZeroShotCaptioner: otherwise. It names each shot from the fixed scene list in
  labels.txt by SigLIP zero-shot, using the embedding already in the index, and
  adds the time of day.

Both describe what happens, never who is in it. Track B output goes through
`neutral_people`, which replaces words for kinds of people with "person" or
"people", and is cut to one line. No face recognition anywhere.

Only picked shots get captions: a 150-second film has about 40 shots, so the model
runs 40 times instead of once per photo.
"""

import re
from collections import Counter

import numpy as np

MAX_CAPTION_CHARS = 70
MAX_TITLE_WORDS = 6
CAPTION_QUESTION = "Describe this photo in one short sentence."
TITLE_QUESTION = ("Write a short, literal title of at most five words for a chapter of a"
                  " photo album with these photos:")

PEOPLE_WORDS = {
    "man": "person", "woman": "person", "boy": "person", "girl": "person",
    "lady": "person", "guy": "person", "child": "person", "kid": "person",
    "baby": "person", "men": "people", "women": "people", "boys": "people",
    "girls": "people", "children": "people", "kids": "people", "ladies": "people",
    "guys": "people",
}


def time_of_day(shot: dict) -> str:
    """A phrase for the hour, or "" when the time came from the file date."""
    if shot.get("time_source") == "mtime":
        return ""
    hour = shot["captured_at"].hour
    if 5 <= hour < 12:
        return "in the morning"
    if 12 <= hour < 17:
        return "in the afternoon"
    if 17 <= hour < 21:
        return "in the evening"
    return "at night"


def neutral_people(text: str) -> str:
    def swap(match):
        word = match.group(0)
        new = PEOPLE_WORDS[word.lower()]
        return new.capitalize() if word[0].isupper() else new

    pattern = r"\b(" + "|".join(PEOPLE_WORDS) + r")\b"
    return re.sub(pattern, swap, text, flags=re.IGNORECASE)


def one_line(text: str, limit: int = MAX_CAPTION_CHARS) -> str:
    """First sentence, one line, at most `limit` characters, ending at a word."""
    text = " ".join(text.split())
    text = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(",;:")
    return text


def sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


class ZeroShotCaptioner:
    """Literal captions from the scene list. Needs SigLIP's text side once."""

    name = "siglip-zero-shot"

    def __init__(self, embedder, labels):
        from cardinal.themes import prompt

        self.labels = labels
        self.label_emb = np.asarray(embedder.embed_texts([prompt(lb) for lb in labels]))
        self.label_of = {}

    def label(self, shot: dict) -> str:
        emb = np.asarray(shot["embedding"], dtype=np.float32)
        return self.labels[int(np.argmax(self.label_emb @ emb))].name

    def caption(self, shot: dict, image=None) -> str:
        name = self.label(shot)
        self.label_of[shot["path"]] = name
        return sentence_case(f"{name} {time_of_day(shot)}".strip()) + "."

    def chapter_title(self, shots: list[dict], captions: list[str]) -> str:
        counts = Counter(self.label_of.get(s["path"]) or self.label(s) for s in shots)
        top = [name for name, _ in counts.most_common(2)]
        return sentence_case(" and ".join(top)) if top else "Untitled"


class TrackBCaptioner:
    """Captions and titles from the Track B model (cardinal/doc_model.py)."""

    name = "track-b"

    def __init__(self, model):
        self.model = model

    def ask(self, question: str, image=None, max_new: int = 32) -> str:
        from cardinal import doc_model

        ids, pixels = [], None
        if image is not None:
            ids, pixels = doc_model.image_inputs(self.model, image, tile=False)  # photos: one view, as trained
        ids = ids + self.model.encode(f"Question: {question}\nAnswer:")
        out = doc_model.generate(self.model, ids, pixels, max_new)
        return self.model.tokenizer.decode(out).strip()

    def caption(self, shot: dict, image=None) -> str:
        text = one_line(neutral_people(self.ask(CAPTION_QUESTION, image)))
        return sentence_case(text.rstrip(".")) + "." if text else ""

    def chapter_title(self, shots: list[dict], captions: list[str]) -> str:
        listed = " ".join(c for c in captions[:12] if c)
        title = one_line(neutral_people(self.ask(f"{TITLE_QUESTION} {listed}", max_new=16)))
        words = title.strip(" .\"'").split()[:MAX_TITLE_WORDS]
        return sentence_case(" ".join(words)) or "Untitled"


def load_captioner(embedder, labels, device: str = "auto"):
    """Track B when its files are in the local model folder, else zero-shot labels."""
    from cardinal import doc_model

    folder = doc_model.model_dir()
    if not doc_model.missing_files(folder):
        return TrackBCaptioner(doc_model.load(folder, doc_model.pick_device(device)))
    return ZeroShotCaptioner(embedder, labels)

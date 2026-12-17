"""`cardinal read FILE` and `cardinal ask QUESTION`. Read top to bottom.

    cardinal read report.pdf                         summarize
    cardinal read report.pdf --question "What was the total?" --pages 2-4
    cardinal read chart.png --question "Which year is highest?"
    cardinal read report.pdf --chat                  ask one question after another
    cardinal ask "What is the boiling point of water?"

1. Pages. A PDF page with a text layer gives its text: the language model
   reads it directly, no vision needed. A page without one (a scan) is
   rendered to an image and goes through the vision encoder. An image file is
   one scanned page. pypdfium2 (PDFium) does the reading and rendering.
2. Calls. Each call is one prompt that fits in `max_tokens` together with its
   answer. Consecutive text pages share calls; a long text is cut into
   windows. Each scanned page is its own call (doc_model.image_inputs tiles it
   when the model was trained with tiling).
3. Answer. One call: its answer is the answer. Several calls: each answers the
   question for its pages, then one last call answers from those notes.
   Anything left out to fit (pages past MAX_CALLS, notes past the budget) is
   reported in the output.

Everything runs locally inside `no_network()` (cardinal/cli.py). Nothing read
from the document is written to disk or logged.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_QUESTION = "Summarize this document."
# Tokens per call, prompt plus answer. SmolLM2-360M reads up to 8192
# (doc_model.CONTEXT_LENGTH), but Track B stage 3 trains on 1024-token rows
# (configs/track_b_stage3.yaml), so longer prompts are untested ground. A
# 3 x 3 tiled page (~580 tokens), a question and a 200-token answer fit in 1024.
DEFAULT_MAX_TOKENS = 1024
DEFAULT_MAX_NEW = 200
# A page whose text layer has fewer visible characters than this is treated as
# a scan: a page number or a stray header is not the page's content.
MIN_TEXT_CHARS = 20
# Render size of a scanned page. Tiling uses at most 3 x 224 = 672 px per side,
# so twice that leaves room to downsample without losing small text.
RENDER_LONG_SIDE = 1344
# A 300-page PDF would mean hundreds of calls; past this, ask for --pages.
MAX_CALLS = 16
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}

# ---------------------------------------------------------------------------
# 1. Pages
# ---------------------------------------------------------------------------


@dataclass
class Page:
    number: int  # 1-based, as a reader counts pages
    text: str | None  # the text layer, or None for a scan
    image: object | None = None  # PIL image when text is None


def parse_pages(spec: str | None, count: int) -> list[int]:
    """'1-3,5' -> [1, 2, 3, 5]. None means every page."""
    if not spec:
        return list(range(1, count + 1))
    numbers = []
    for part in spec.split(","):
        first, _, last = part.strip().partition("-")
        start, end = int(first), int(last or first)
        if not 1 <= start <= end <= count:
            raise ValueError(f"pages {part!r} out of range: the document has {count}")
        numbers += range(start, end + 1)
    return sorted(set(numbers))


def visible_chars(text: str) -> int:
    return sum(not c.isspace() for c in text)


def pdf_pages(path: Path, spec: str | None) -> list[Page]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        pages = []
        for number in parse_pages(spec, len(pdf)):
            page = pdf[number - 1]
            # PDFium separates lines with \r\n (pypdfium2 docs).
            text = page.get_textpage().get_text_range().replace("\r\n", "\n")
            if visible_chars(text) >= MIN_TEXT_CHARS:
                pages.append(Page(number, text.strip()))
            else:
                scale = RENDER_LONG_SIDE / max(page.get_size())
                image = page.render(scale=scale).to_pil().convert("RGB")
                pages.append(Page(number, None, image))
        return pages
    finally:
        pdf.close()  # closes its pages too


def image_page(path: Path, spec: str | None) -> list[Page]:
    from PIL import Image

    parse_pages(spec, 1)  # an image is page 1; reject --pages 2
    with Image.open(path) as image:
        return [Page(1, None, image.convert("RGB"))]


def load_pages(path: Path, spec: str | None) -> list[Page]:
    if path.suffix.lower() == ".pdf":
        return pdf_pages(path, spec)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        return image_page(path, spec)
    raise ValueError(f"not a PDF or an image: {path.name}")


# ---------------------------------------------------------------------------
# 2. Calls: prompts that fit the token budget
# ---------------------------------------------------------------------------


@dataclass
class Call:
    pages: list[int]
    ids: list[int]
    pixels: object | None = None  # (V, 3, S, S) for a scanned page


def question_ids(model, question: str, after_text: bool) -> list[int]:
    # Training puts the image before "Question:"; document text takes its place.
    # Page text already ends in a blank line; a cut window does not, so add one newline.
    prefix = "\n" if after_text else ""
    return model.encode(f"{prefix}Question: {question}\nAnswer:")


def text_windows(model, pages: list[Page], room: int) -> list[tuple[list[int], list[int]]]:
    """(page numbers, token ids) windows of at most `room` tokens, in page order.
    A page longer than a window is split across windows."""
    windows: list[tuple[list[int], list[int]]] = [([], [])]
    for page in pages:
        ids = model.encode(page.text + "\n\n")
        while ids:
            numbers, window = windows[-1]
            if len(window) == room:
                windows.append(([], []))
                numbers, window = windows[-1]
            take = ids[: room - len(window)]
            window += take
            ids = ids[len(take) :]
            if page.number not in numbers:
                numbers.append(page.number)
    return [w for w in windows if w[1]]


def build_calls(model, pages: list[Page], question: str, max_tokens: int, max_new: int):
    """Calls in page order: runs of text pages become windows, scans one call each."""
    from cardinal import doc_model

    room = max_tokens - max_new - len(question_ids(model, question, after_text=True))
    if room < 1:
        raise ValueError("the question leaves no room for the document; raise --max-tokens")
    calls, run = [], []
    for page in pages + [None]:  # None flushes the last run of text pages
        if page is not None and page.text is not None:
            run.append(page)
            continue
        for numbers, ids in text_windows(model, run, room) if run else []:
            calls.append(Call(numbers, ids + question_ids(model, question, after_text=True)))
        run = []
        if page is not None:
            image_ids, pixels = doc_model.image_inputs(model, page.image)
            ids = image_ids + question_ids(model, question, after_text=False)
            if len(ids) > max_tokens - max_new:
                raise ValueError(f"page {page.number} needs {len(ids)} tokens; raise --max-tokens")
            calls.append(Call([page.number], ids, pixels))
    return calls


# ---------------------------------------------------------------------------
# 3. Answer
# ---------------------------------------------------------------------------


def page_label(numbers: list[int]) -> str:
    if len(numbers) == 1:
        return f"Page {numbers[0]}"
    return f"Pages {numbers[0]}-{numbers[-1]}"


def answer_call(model, call: Call, max_new: int, on_token=None) -> str:
    from cardinal import doc_model

    out = doc_model.generate(model, call.ids, call.pixels, max_new, on_token)
    return model.tokenizer.decode(out).strip()


def streamer(tokenizer):
    """An on_token callback that prints the answer as it grows.

    It decodes all ids so far and prints only the new characters: one token can
    be part of a character, and a lone token decodes differently from the same
    token in context. A trailing replacement character means a character is
    still incomplete, so it waits for the next token.
    """
    shown = ""

    def on_token(ids: list[int]) -> None:
        nonlocal shown
        text = tokenizer.decode(ids).lstrip()
        if text.endswith("\ufffd") or not text.startswith(shown):
            return
        print(text[len(shown):], end="", flush=True)
        shown = text

    return on_token


def combine(model, notes: list[tuple[str, str]], question, max_tokens, max_new, on_token=None):
    """One last call that answers from the per-part notes. Returns (answer, notes kept)."""
    tail = question_ids(model, question, after_text=True)
    room = max_tokens - max_new - len(tail)
    ids, kept = [], 0
    for label, answer in notes:
        line = model.encode(f"{label}: {answer}\n")
        if len(ids) + len(line) > room:
            break
        ids += line
        kept += 1
    out = answer_call(model, Call([], ids + tail), max_new, on_token)
    return out, kept


def read_document(model, pages: list[Page], question: str, max_tokens: int, max_new: int,
                  stream: bool = False):  # fmt: skip
    """Returns (answer, per-part notes, messages for the user).

    stream=True prints as it goes: each part's note when it is done, then the
    final answer token by token. print_answer then prints only the messages.
    """
    calls = build_calls(model, pages, question, max_tokens, max_new)
    messages = []
    if len(calls) > MAX_CALLS:
        last = calls[MAX_CALLS - 1].pages[-1]
        messages.append(
            f"Truncated: read up to page {last} ({MAX_CALLS} of {len(calls)} parts). "
            "Use --pages to choose a range."
        )
        calls = calls[:MAX_CALLS]
    show = streamer(model.tokenizer) if stream else None
    if len(calls) == 1:
        if stream:
            print()
        return answer_call(model, calls[0], max_new, show), [], messages
    notes = []
    for call in calls:
        notes.append((page_label(call.pages), answer_call(model, call, max_new)))
        if stream:
            print(f"  {notes[-1][0]}: {notes[-1][1]}", flush=True)
    if stream:
        print()
    answer, kept = combine(model, notes, question, max_tokens, max_new, show)
    if kept < len(notes):
        messages.append(
            f"Truncated: the final answer used the notes of {kept} of {len(notes)} parts "
            f"to fit --max-tokens {max_tokens}."
        )
    return answer, notes, messages


def describe_pages(pages: list[Page]) -> str:
    text = [str(p.number) for p in pages if p.text is not None]
    scans = [str(p.number) for p in pages if p.text is None]
    parts = []
    if text:
        parts.append(f"text layer: {', '.join(text)}")
    if scans:
        parts.append(f"read as images: {', '.join(scans)}")
    return f"Read {len(pages)} page(s) ({'; '.join(parts)})."


# ---------------------------------------------------------------------------
# 4. Commands
# ---------------------------------------------------------------------------


def check_budget(max_tokens: int, max_new: int) -> None:
    from cardinal.doc_model import CONTEXT_LENGTH

    if not 0 < max_new < max_tokens <= CONTEXT_LENGTH:
        raise ValueError(
            f"need 0 < --max-new-tokens < --max-tokens <= {CONTEXT_LENGTH} "
            "(SmolLM2-360M's context length)"
        )


def load_model(folder: Path | None, device_name: str):
    """The loaded model, or None after printing how to get it."""
    from cardinal import doc_model

    folder = folder or doc_model.model_dir()
    if doc_model.missing_files(folder):
        print(doc_model.missing_model_message(folder), file=sys.stderr)
        return None
    return doc_model.load(folder, doc_model.pick_device(device_name))


def run_read(path: Path, question: str | None, pages_spec, max_tokens, max_new, folder, device,
             chat: bool = False) -> int:  # fmt: skip
    check_budget(max_tokens, max_new)
    pages = load_pages(path, pages_spec)
    model = load_model(folder, device)
    if model is None:
        return 1
    print(describe_pages(pages))
    if not chat:
        print_answer(*read_document(model, pages, question or DEFAULT_QUESTION, max_tokens, max_new,
                                    stream=True), streamed=True)  # fmt: skip
        return 0
    # Chat: the model and the pages load once. Image vectors are cached, so only
    # the first question pays for the vision encoder.
    model.image_cache = {}
    print('Ask about the document. A blank line, "exit" or Ctrl-D ends.')
    while True:
        if question is None:
            question = next_question()
            if question is None:
                return 0
        try:
            print_answer(*read_document(model, pages, question, max_tokens, max_new, stream=True),
                         streamed=True)  # fmt: skip
        except ValueError as error:  # e.g. a question too long for --max-tokens
            print(f"error: {error}")
        question = None


def next_question() -> str | None:
    """The next typed question, or None at a blank line, exit, quit or end of input."""
    try:
        text = input("> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    return None if text.lower() in ("", "exit", "quit") else text


def print_answer(answer: str, notes: list[tuple[str, str]], messages: list[str],
                 streamed: bool = False) -> None:  # fmt: skip
    if streamed:  # notes and answer are on screen already; end the answer's line
        print()
    else:
        for label, note in notes:
            print(f"  {label}: {note}")
        print()
        print(answer)
    for message in messages:
        print(message)
    print()


def run_ask(question: str, max_tokens, max_new, folder, device) -> int:
    check_budget(max_tokens, max_new)
    model = load_model(folder, device)
    if model is None:
        return 1
    ids = question_ids(model, question, after_text=False)
    if len(ids) > max_tokens - max_new:
        raise ValueError(f"the question is {len(ids)} tokens; raise --max-tokens")
    answer_call(model, Call([], ids), max_new, streamer(model.tokenizer))
    print()
    return 0

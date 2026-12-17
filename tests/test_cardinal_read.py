"""`cardinal read` and `cardinal ask` on synthetic PDFs and a tiny random model. No network.

The PDFs are written here: one page with a text layer (hand-written PDF with
Helvetica text), one scanned page (an image only, saved by Pillow).
"""

import pypdfium2 as pdfium
import pytest
import torch
from PIL import Image, ImageDraw

from cardinal import cli, doc_model, read
from model.lm import LMConfig
from model.vision import VisionConfig
from model.vlm import VLM

# 32 px images, 8 px patches: 16 patches -> 4 image tokens after the 2x2 pixel shuffle.
TINY_CONFIG = {
    "model": {
        "vision": {"image_size": 32, "patch_size": 8, "hidden_size": 32, "num_layers": 1,
                   "num_heads": 2, "mlp_size": 64},
        "lm": {"hidden_size": 24, "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
               "mlp_size": 48},
        "pixel_shuffle": 2,
    },
    "pack": {"image_tokens": 4, "image_token_id": -200},
    "load": {"image_size": 32},
}  # fmt: skip
TILING = {"tile_size": 32, "max_grid": 3, "max_side": 96}


# ---------------------------------------------------------------------------
# Synthetic documents
# ---------------------------------------------------------------------------


def text_pdf_bytes(lines: list[str]) -> bytes:
    """A one-page PDF whose text layer holds `lines` (Helvetica, standard 14 font)."""
    body = " ".join(f"({line}) Tj 0 -16 Td" for line in lines)
    stream = f"BT /F1 12 Tf 72 720 Td {body} ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def scan_image(width=300, height=400) -> Image.Image:
    image = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(image).text((20, 20), "Scanned page, no text layer", fill="black")
    return image


def make_pdf(path, page_lines: list[list[str] | None]) -> None:
    """A PDF with one page per entry: lines -> a text page, None -> a scanned page."""
    pdf = pdfium.PdfDocument.new()
    for i, lines in enumerate(page_lines):
        part = path.parent / f"part{i}.pdf"
        if lines is None:
            scan_image().save(part)  # Pillow writes the image as a PDF page
        else:
            part.write_bytes(text_pdf_bytes(lines))
        src = pdfium.PdfDocument(part)
        pdf.import_pages(src)
        src.close()
    pdf.save(path)
    pdf.close()


TEXT = ["The quarterly report lists revenue of 120 units.", "Costs were 80 units."]


# ---------------------------------------------------------------------------
# A tiny random model, saved the way train/train.py saves checkpoints
# ---------------------------------------------------------------------------


def tiny_model_dir(tmp_path, tiling=False):
    from pipeline import pack

    torch.manual_seed(0)
    tokenizer = pack.load_tokenizer()  # SmolLM2 tokenizer from the local cache
    cfg = {**TINY_CONFIG, "pack": {**TINY_CONFIG["pack"]}}
    if tiling:
        cfg["pack"]["tiling"] = TILING
    model = doc_model.build_vlm(cfg, len(tokenizer))
    folder = tmp_path / ("tiny-tiled" if tiling else "tiny")
    folder.mkdir()
    torch.save({"model": model.state_dict(), "config": cfg, "vocab": None, "step": 0},
               folder / "checkpoint.pt")  # fmt: skip
    tokenizer.save_pretrained(folder)
    return folder


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    folder = tiny_model_dir(tmp_path_factory.mktemp("model"))
    return doc_model.load(folder, torch.device("cpu"))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_parse_pages():
    assert read.parse_pages(None, 3) == [1, 2, 3]
    assert read.parse_pages("1-2,2,5", 5) == [1, 2, 5]
    with pytest.raises(ValueError):
        read.parse_pages("2-4", 3)


def test_text_pages_use_text_layer_and_scans_are_rendered(tmp_path):
    path = tmp_path / "doc.pdf"
    make_pdf(path, [TEXT, None, TEXT])

    pages = read.load_pages(path, "1-2")

    assert [p.number for p in pages] == [1, 2]
    assert "revenue of 120 units" in pages[0].text and pages[0].image is None
    assert pages[1].text is None
    assert max(pages[1].image.size) == read.RENDER_LONG_SIDE


def test_cached_greedy_matches_full_forward():
    # The KV cache must not change the answer: compare with one full forward per token.
    torch.manual_seed(0)
    vlm = VLM(VisionConfig(**TINY_CONFIG["model"]["vision"]),
              LMConfig(vocab_size=50, **TINY_CONFIG["model"]["lm"])).eval()  # fmt: skip

    class Tok:
        eos_token_id = 49

    model = doc_model.LoadedModel(vlm, Tok(), TINY_CONFIG, torch.device("cpu"))
    model.encode = lambda text: [48]  # "\n" -> 48
    ids = [-200] * 4 + [5, 6, 7]
    pixels = torch.randn(1, 3, 32, 32)

    cached = doc_model.generate(model, ids, pixels, max_new=12)

    full, seq = [], list(ids)
    with torch.no_grad():
        for _ in range(12):
            logits, _ = vlm(torch.tensor([seq]), pixels)
            next_id = int(logits[0, -1].argmax())
            if next_id in (48, 49):
                break
            full.append(next_id)
            seq.append(next_id)
    assert cached == full and len(cached) > 0


def test_long_text_is_cut_into_windows_that_fit(tiny):
    pages = [read.Page(n, " ".join(f"word{n}_{i}" for i in range(300))) for n in (1, 2)]
    calls = read.build_calls(tiny, pages, "What is this?", max_tokens=256, max_new=32)
    assert len(calls) > 2
    assert all(len(c.ids) <= 256 - 32 for c in calls)
    assert calls[0].pages == [1] and calls[-1].pages == [2]
    assert all(c.pixels is None for c in calls)


def test_scanned_page_single_view_without_tiling(tiny):
    calls = read.build_calls(tiny, [read.Page(1, None, scan_image())], "Q?", 256, 32)
    assert calls[0].pixels.shape == (1, 3, 32, 32)
    assert calls[0].ids.count(-200) == 4


def test_scanned_page_is_tiled_when_the_model_was_trained_with_tiling(tmp_path):
    model = doc_model.load(tiny_model_dir(tmp_path, tiling=True), torch.device("cpu"))
    # 300 x 400 shrinks to 72 x 96: grid 3 rows x 2 cols, plus the global view.
    ids, pixels = doc_model.image_inputs(model, scan_image())
    assert pixels.shape == (7, 3, 32, 32)
    assert ids.count(-200) == 7 * 4
    assert pixels.min() >= -1 and pixels.max() <= 1


def test_half_checkpoint_halves_the_file_and_loads_as_float32_on_cpu(tmp_path):
    folder = tiny_model_dir(tmp_path)
    path = folder / "checkpoint.pt"
    before = path.stat().st_size
    doc_model.save_half(path)
    assert path.stat().st_size < 0.6 * before
    saved = torch.load(path, weights_only=True)["model"]
    assert all(v.dtype == torch.bfloat16 for v in saved.values() if v.is_floating_point())
    model = doc_model.load(folder, torch.device("cpu"))
    assert next(model.vlm.parameters()).dtype == torch.float32  # run_dtype on CPU
    ids, pixels = doc_model.image_inputs(model, Image.new("RGB", (64, 64)), tile=False)
    assert doc_model.generate(model, ids, pixels, 2) is not None


def test_chat_answers_each_question_and_encodes_the_page_once(tmp_path, capsys, monkeypatch):
    path = tmp_path / "scan.png"
    scan_image().save(path)
    folder = tiny_model_dir(tmp_path)
    typed = iter(["What is the total?", "And the date?", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))
    encoded = []  # one entry per vision encoder run
    original_load = doc_model.load

    def counting_load(*args, **kwargs):
        model = original_load(*args, **kwargs)
        embed = model.vlm.embed_images
        model.vlm.embed_images = lambda *a, **k: encoded.append(1) or embed(*a, **k)
        return model

    monkeypatch.setattr(doc_model, "load", counting_load)
    code = cli.main(["read", str(path), "--chat", "--question", "Summarize.", "--model", str(folder),
                     "--device", "cpu", "--max-new-tokens", "2"])  # fmt: skip

    out = capsys.readouterr().out
    assert code == 0
    assert out.count("Read 1 page(s)") == 1  # pages and model loaded once
    assert 'A blank line, "exit" or Ctrl-D ends.' in out
    assert len(encoded) == 1  # three questions, one vision encoder run


def test_streamer_prints_exactly_the_answer_piece_by_piece(capsys):
    from pipeline import pack

    tokenizer = pack.load_tokenizer()
    text = " Total due: $1,284.50 — café über 2026"  # dash and accents span tokens
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    on_token = read.streamer(tokenizer)
    for n in range(1, len(ids) + 1):
        on_token(ids[:n])
    assert capsys.readouterr().out == tokenizer.decode(ids).lstrip()


def test_chat_ends_at_end_of_input(tmp_path, capsys, monkeypatch):
    path = tmp_path / "scan.png"
    scan_image().save(path)
    folder = tiny_model_dir(tmp_path)

    def eof(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    code = cli.main(["read", str(path), "--chat", "--model", str(folder), "--device", "cpu"])
    assert code == 0


def test_read_end_to_end(tmp_path, capsys):
    path = tmp_path / "doc.pdf"
    make_pdf(path, [TEXT, None])
    folder = tiny_model_dir(tmp_path)

    code = cli.main(["read", str(path), "--model", str(folder), "--device", "cpu",
                     "--max-new-tokens", "4"])  # fmt: skip

    out = capsys.readouterr().out
    assert code == 0
    assert "Read 2 page(s) (text layer: 1; read as images: 2)." in out
    assert "Page 1:" in out and "Page 2:" in out


def test_read_reports_truncation(tmp_path, capsys):
    path = tmp_path / "long.pdf"
    make_pdf(path, [[f"Line {i} of a long page with several words." for i in range(40)]] * 3)
    folder = tiny_model_dir(tmp_path)

    code = cli.main(["read", str(path), "--model", str(folder), "--device", "cpu",
                     "--max-tokens", "48", "--max-new-tokens", "2"])  # fmt: skip

    assert code == 0
    assert "Truncated:" in capsys.readouterr().out


def test_ask_and_missing_model(tmp_path, capsys):
    folder = tiny_model_dir(tmp_path)
    assert cli.main(["ask", "Why is the sky blue?", "--model", str(folder), "--device", "cpu",
                     "--max-new-tokens", "3"]) == 0  # fmt: skip

    assert cli.main(["ask", "Hi?", "--model", str(tmp_path / "none")]) == 1
    assert "does not download models" in capsys.readouterr().err


def test_photos_are_one_view_even_with_a_tiling_model(tmp_path, monkeypatch):
    # Training tiles only document sources; photo captions must match that.
    from cardinal import captions

    model = doc_model.load(tiny_model_dir(tmp_path, tiling=True), torch.device("cpu"))
    ids, pixels = doc_model.image_inputs(model, scan_image(), tile=False)
    assert pixels.shape == (1, 3, 32, 32)
    assert ids.count(-200) == 4

    seen, real = [], doc_model.image_inputs
    monkeypatch.setattr(doc_model, "image_inputs",
                        lambda m, image, tile=True: seen.append(tile) or real(m, image, tile))
    captions.TrackBCaptioner(model).ask("Describe.", scan_image(), max_new=2)
    assert seen == [False]

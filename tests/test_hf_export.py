"""scripts/export_hf.py: the exported folder loads with transformers Auto classes
and trust_remote_code, and answers as cardinal/doc_model.py does. No network.

A tiny random model stands in for Track B (tests/test_cardinal_read.py). Its
LM weights are scaled up so greedy decoding picks a different token at most
steps; at the default scale it repeats one token, which would not show a
broken KV cache.
"""

import importlib.util
import re
from pathlib import Path

import pytest
import torch
from test_cardinal_read import scan_image, tiny_model_dir
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor

from cardinal import doc_model, offline

ROOT = Path(__file__).resolve().parent.parent
QUESTION = "What is the total due?"
MAX_NEW = 16


def load_export_script():
    spec = importlib.util.spec_from_file_location("export_hf", ROOT / "scripts" / "export_hf.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def varied_tiny_model(tmp_path, tiling: bool) -> Path:
    """A tiny checkpoint with bf16 weights, as the real one is stored."""
    folder = tiny_model_dir(tmp_path, tiling=tiling)
    path = folder / "checkpoint.pt"
    state = torch.load(path, weights_only=True)
    for name, weight in state["model"].items():
        if name.startswith("lm.") and "norm" not in name:
            weight.mul_(10)
    torch.save(state, path)
    # Export writes bf16; rounding the source the same way makes both sides
    # run the same numbers in float32.
    doc_model.save_half(path)
    return folder


class Pair:
    """The reference model and the exported one, built from the same checkpoint."""

    def __init__(self, tmp_path, tiling: bool):
        self.source = varied_tiny_model(tmp_path, tiling)
        self.out = tmp_path / ("hf-tiled" if tiling else "hf")
        load_export_script().export(self.source, self.out)
        self.ref = doc_model.load(self.source, torch.device("cpu"))
        kwargs = {"trust_remote_code": True, "local_files_only": True}
        self.model = AutoModelForCausalLM.from_pretrained(self.out, dtype=torch.float32, **kwargs)
        self.processor = AutoProcessor.from_pretrained(self.out, **kwargs)

    def ref_inputs(self, image, tile=True):
        ids, pixels = doc_model.image_inputs(self.ref, image, tile=tile)
        return ids + self.ref.encode(f"Question: {QUESTION}\nAnswer:"), pixels


@pytest.fixture(scope="module", params=[True, False], ids=["tiled", "untiled"])
def pair(request, tmp_path_factory):
    return Pair(tmp_path_factory.mktemp("export"), tiling=request.param)


def test_processor_builds_the_reference_inputs(pair):
    inputs = pair.processor(images=scan_image(), text=QUESTION, return_tensors="pt")
    ids, pixels = pair.ref_inputs(scan_image())
    assert inputs["input_ids"][0].tolist() == ids
    assert torch.equal(inputs["pixel_values"], pixels)
    # 300 x 400 under the tiny tiling rule: 3 x 2 tiles plus a global view.
    assert pixels.shape[0] == (7 if pair.ref.cfg["pack"].get("tiling") else 1)


def test_tile_false_gives_one_view(pair):
    inputs = pair.processor(images=scan_image(), text=QUESTION, tile=False, return_tensors="pt")
    assert inputs["pixel_values"].shape[0] == 1
    assert inputs["input_ids"][0].tolist() == pair.ref_inputs(scan_image(), tile=False)[0]


def test_logits_match_doc_model(pair):
    inputs = pair.processor(images=scan_image(), text=QUESTION, return_tensors="pt")
    ids, pixels = pair.ref_inputs(scan_image())
    with torch.no_grad():
        logits = pair.model(**inputs).logits
        # use_sdpa: the exported model runs PyTorch's fused attention, as
        # doc_model does. The step-by-step kernel sums in another order.
        ref_logits, _ = pair.ref.vlm(torch.tensor([ids]), pixels, use_sdpa=True)
        cache = [None] * len(pair.ref.vlm.lm.blocks)
        ref_last = doc_model.cached_forward(
            pair.ref.vlm.lm, doc_model.prompt_embeds(pair.ref, ids, pixels), 0, cache
        )
    assert logits.shape == ref_logits.shape
    torch.testing.assert_close(logits, ref_logits, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(logits[:, -1:], ref_last, atol=1e-4, rtol=1e-4)


def strip_stop(ids: list[int], generation_config) -> list[int]:
    """generate() keeps the stop token it ended on; doc_model.generate does not."""
    stops = set(generation_config.eos_token_id)
    return ids[:-1] if ids and ids[-1] in stops else ids


def test_greedy_ids_match_doc_model_with_and_without_cache(pair):
    inputs = pair.processor(images=scan_image(), text=QUESTION, return_tensors="pt")
    ids, pixels = pair.ref_inputs(scan_image())
    expected = doc_model.generate(pair.ref, ids, pixels, MAX_NEW)
    assert len(set(expected)) > 3, "the tiny model should not repeat one token"

    for use_cache in (True, False):
        out = pair.model.generate(**inputs, max_new_tokens=MAX_NEW, use_cache=use_cache)
        new = out[0, len(ids) :].tolist()
        assert strip_stop(new, pair.model.generation_config) == expected, f"use_cache={use_cache}"


def test_answer_helper_and_decode(pair):
    ids, pixels = pair.ref_inputs(scan_image())
    expected = pair.ref.tokenizer.decode(doc_model.generate(pair.ref, ids, pixels, MAX_NEW))
    answer = pair.model.answer(scan_image(), QUESTION, pair.processor, max_new_tokens=MAX_NEW)
    assert answer == expected.strip()
    # Decoding a whole output skips the image placeholders (-200) instead of failing.
    out = pair.model.generate(**pair.processor(images=scan_image(), text=QUESTION, return_tensors="pt"),
                              max_new_tokens=2)  # fmt: skip
    assert "Question:" in pair.processor.decode(out[0])


def test_image_text_to_text_auto_class_loads_the_same_model(pair):
    model = AutoModelForImageTextToText.from_pretrained(
        pair.out, trust_remote_code=True, local_files_only=True
    )
    assert type(model).__name__ == "CardinalForConditionalGeneration"
    # dtype from config.json: the weights stay bf16 unless the caller asks otherwise.
    assert model.dtype == torch.bfloat16


def test_load_and_generate_open_no_socket(pair):
    kwargs = {"trust_remote_code": True, "local_files_only": True}
    with offline.no_network():
        model = AutoModelForCausalLM.from_pretrained(pair.out, dtype=torch.float32, **kwargs)
        processor = AutoProcessor.from_pretrained(pair.out, **kwargs)
        model.answer(scan_image(), QUESTION, processor, max_new_tokens=4)


def test_exported_code_does_not_import_cardinal(pair):
    files = sorted(pair.out.glob("*.py"))
    assert {f.name for f in files} >= {"modeling_cardinal.py", "processing_cardinal.py", "lm.py"}
    for f in files:
        text = f.read_text()
        assert not re.search(r"^\s*(from|import)\s+(cardinal|model)\b", text, re.MULTILINE), f.name


def test_cardinal_runs_the_exported_folder_like_the_checkpoint(pair):
    # The published folder has no checkpoint.pt: doc_model reads model.safetensors
    # and cardinal_config.json instead, and must give the same answer.
    assert not (pair.out / doc_model.CHECKPOINT).exists()
    assert doc_model.missing_files(pair.out) == []
    published = doc_model.load(pair.out, torch.device("cpu"))
    assert published.cfg == pair.ref.cfg
    ids, pixels = pair.ref_inputs(scan_image())
    assert doc_model.generate(published, ids, pixels, 8) == doc_model.generate(pair.ref, ids, pixels, 8)


def test_published_folder_without_its_config_is_reported_missing(pair, tmp_path):
    folder = tmp_path / "partial"
    folder.mkdir()
    for name in (doc_model.SAFETENSORS, *doc_model.TOKENIZER_FILES):
        (folder / name).write_bytes((pair.out / name).read_bytes())
    assert doc_model.missing_files(folder) == [doc_model.CARDINAL_CONFIG]

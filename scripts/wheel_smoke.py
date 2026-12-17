"""End-to-end smoke test of an installed Cardinal wheel. Run by scripts/check_wheel.sh.

Usage (from outside the repo, with the venv the wheel went into):

    <venv>/bin/python -I scripts/wheel_smoke.py <empty work folder>

`-I` keeps the repo off sys.path, so every import below comes from the wheel.
Everything runs offline: the media is generated here, and a fake embedder stands
in for SigLIP (the same idea as tests/test_cardinal_synthetic.py), because CI must
not download weights and `cardinal setup` is the only command allowed to.
The commands run through cardinal.cli.main, so each one is inside no_network().
"""

import copy
import hashlib
import importlib.util
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np
from PIL import Image

N_PHOTOS = 20
DIM = 32


class FakeEmbedder:
    """Stands in for SigLIP: deterministic unit vectors, near-uniform label scores.

    Near-uniform scores keep every photo below the screenshot/document threshold,
    so none is excluded.
    """

    dim = DIM
    logit_scale = 1.0
    logit_bias = 0.0

    def embed_images(self, images):
        rows = [np.asarray(image.resize((4, 4)), dtype=np.float32).ravel()[:DIM] + 1.0
                for image in images]
        return unit_rows(np.stack(rows))

    def embed_texts(self, texts):
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
            rows.append(np.random.default_rng(seed).normal(size=DIM))
        return unit_rows(np.stack(rows).astype(np.float32))


def unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def check(condition: bool, message: str) -> None:
    if not condition:
        sys.exit(f"FAIL: {message}")
    print(f"ok  {message}")


def check_installed_layout() -> None:
    import cardinal
    from cardinal import vlm_code

    site = Path(sysconfig.get_paths()["purelib"]).resolve()
    check(Path(cardinal.__file__).resolve().is_relative_to(site),
          f"cardinal imports from site-packages ({site})")
    check(vlm_code.vlm.__name__ == "cardinal._vlm.vlm", "VLM code comes from cardinal._vlm")
    check(importlib.util.find_spec("model") is None, "no top-level `model` package installed")
    check(importlib.util.find_spec("pipeline") is None, "no top-level `pipeline` package installed")


def check_tiny_vlm() -> None:
    """The `read`/`ask` path (doc_model) on a tiny random VLM: build, tile, generate."""
    import torch

    from cardinal import doc_model

    class CharTokenizer:
        eos_token_id = 0

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1 + ord(c) % 40 for c in text]}

    cfg = {
        "model": {
            "vision": {"image_size": 32, "patch_size": 8, "hidden_size": 32, "num_layers": 1,
                       "num_heads": 2, "mlp_size": 64},
            "lm": {"hidden_size": 24, "num_layers": 2, "num_heads": 4, "num_kv_heads": 2,
                   "mlp_size": 48},
            "pixel_shuffle": 2,
        },
        "pack": {"image_tokens": 4},
        "load": {"image_size": 32},
    }
    torch.manual_seed(0)
    vlm = doc_model.build_vlm(cfg, vocab_size=50).eval()
    model = doc_model.LoadedModel(vlm, CharTokenizer(), cfg, torch.device("cpu"))
    image_ids, pixels = doc_model.image_inputs(model, Image.new("RGB", (64, 48), "gray"))
    out = doc_model.generate(model, image_ids + model.encode("what is this?"), pixels, 5)
    check(len(out) <= 5 and all(0 <= t < 50 for t in out), f"tiny VLM generates {out}")


def make_library(folder: Path) -> None:
    """Twenty 2000x1500 noise-and-gradient JPEGs with camera EXIF dates spread over 2026."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(N_PHOTOS):
        base = np.linspace(0, 255, 2000, dtype=np.float32)[None, :, None]
        tint = rng.integers(0, 255, size=3)
        pixels = 0.5 * base + 0.5 * tint + rng.normal(scale=20, size=(1500, 2000, 3))
        image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
        exif = Image.Exif()
        exif[271] = "SyntheticCam"
        exif[272] = "Model 1"
        month, day = 1 + i % 12, 1 + i
        exif.get_ifd(0x8769)[36867] = f"2026:{month:02d}:{day:02d} 10:{i:02d}:00"
        image.save(folder / f"img_{i:02d}.jpg", exif=exif, quality=90)


def main(work: Path) -> None:
    os.environ["CARDINAL_HOME"] = str(work / "home")
    from cardinal import cli, config, indexer, paths

    check_installed_layout()
    check_tiny_vlm()

    library = work / "library"
    make_library(library)
    # Tests replace the embedder the same way (tests/test_cardinal_index.py).
    indexer.load_default_embedder = FakeEmbedder
    # A short, small film so CI stays fast.
    settings = copy.deepcopy(config.load())
    settings["film"].update(width=320, height=180, documentary_seconds=45, trailer_seconds=12)
    config.load = lambda: settings

    check(cli.main(["index", str(library)]) == 0, "cardinal index")
    check(cli.main(["excluded"]) == 0, "cardinal excluded")
    check(cli.main(["cards"]) == 0, "cardinal cards")
    cards = sorted(paths.cards_out_dir().glob("*.png"))
    check(len(cards) > 0, f"{len(cards)} card PNGs written")
    for card in cards:
        with Image.open(card) as image:
            check(len(image.getexif()) == 0, f"{card.name} has no EXIF")

    check(cli.main(["documentary"]) == 0, "cardinal documentary")
    films = sorted(paths.film_out_dir().glob("*.mp4"))
    check(len(films) == 1, f"film written: {[f.name for f in films]}")
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", str(films[0])],
                           capture_output=True, text=True, check=True)
    check(float(probe.stdout) > 5, f"film is {float(probe.stdout):.1f} s long")
    print("wheel smoke: all checks passed")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())

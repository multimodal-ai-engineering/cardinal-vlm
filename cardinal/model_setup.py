"""`cardinal setup`: the only code in Cardinal that uses the network.

It downloads the models listed in cardinal/models.lock.json at pinned commits:
SigLIP (photo search) and the Track B model (captions, `read`, `ask`), then
checks each file's sha256 against the manifest. Runtime commands load the model
from the local folder and verify the same hashes, so a swapped or partial file is
caught before it is used.
"""

import json
from importlib import resources
from pathlib import Path

from cardinal import paths
from cardinal.hashing import sha256_file

# One place to change each model. Each must match a key in models.lock.json.
SIGLIP_MODEL_ID = "google/siglip-base-patch16-224"
TRACK_B_MODEL_ID = "multimodal-ai-engineering/cardinal-vlm"


def load_manifest() -> dict:
    text = resources.files("cardinal").joinpath("models.lock.json").read_text()
    return json.loads(text)


def model_entry(model_id: str = SIGLIP_MODEL_ID) -> dict:
    manifest = load_manifest()
    if model_id not in manifest["models"]:
        raise KeyError(f"{model_id} is not in models.lock.json")
    return manifest["models"][model_id]


def local_model_dir(model_id: str = SIGLIP_MODEL_ID) -> Path:
    if model_id == TRACK_B_MODEL_ID:
        # The folder `cardinal read`, `ask` and `captions` load from (doc_model.model_dir).
        from cardinal import doc_model

        return doc_model.model_dir()
    entry = model_entry(model_id)
    # The revision is part of the path so two pins never share files.
    return paths.models_dir() / model_id.replace("/", "--") / entry["revision"]


def verify(model_id: str = SIGLIP_MODEL_ID) -> list[str]:
    """Return a list of problems with the local copy. Empty means it is good."""
    folder = local_model_dir(model_id)
    problems = []
    for name, expected in model_entry(model_id)["files"].items():
        path = folder / name
        if not path.exists():
            problems.append(f"missing {name}")
        elif sha256_file(path) != expected["sha256"]:
            problems.append(f"sha256 mismatch for {name}")
    return problems


def download(model_id: str = SIGLIP_MODEL_ID) -> Path:
    # Imported here so the rest of Cardinal never loads the Hub client.
    from huggingface_hub import hf_hub_download

    entry = model_entry(model_id)
    folder = local_model_dir(model_id)
    folder.mkdir(parents=True, exist_ok=True)
    for name in entry["files"]:
        hf_hub_download(
            repo_id=model_id,
            filename=name,
            revision=entry["revision"],
            local_dir=folder,
        )
    return folder


def set_up(model_id: str) -> int:
    if not verify(model_id):
        print(f"{model_id} is already set up in {local_model_dir(model_id)}")
        return 0
    print(f"Downloading {model_id} at {model_entry(model_id)['revision'][:12]} ...")
    folder = download(model_id)
    problems = verify(model_id)
    if problems:
        for problem in problems:
            print(f"error: {problem}")
        return 1
    print(f"Verified {len(model_entry(model_id)['files'])} files in {folder}")
    return 0


def run_setup(model_ids: tuple[str, ...] = (SIGLIP_MODEL_ID, TRACK_B_MODEL_ID)) -> int:
    return max(set_up(model_id) for model_id in model_ids)

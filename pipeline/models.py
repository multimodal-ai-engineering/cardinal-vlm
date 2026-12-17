"""Pinned Hugging Face models used by the pipeline, and the one command that fetches them.

Stages 5 (score) and 7 (pack) load these with `local_files_only=True`, so a
pipeline run never downloads anything. Weights arrive only through:

    uv run python -m pipeline.models     # or `make models`

The pins (repo, revision, files) are in model/pins.py, shared with model/loaders.py.
"""

import argparse

from model.pins import SIGLIP, SMOLLM2_TOKENIZER


def local_path(spec: dict) -> str:
    """Path of the cached snapshot. Raises if `make models` has not run."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        spec["repo_id"],
        revision=spec["revision"],
        allow_patterns=spec["allow_patterns"],
        local_files_only=True,
    )


def fetch(spec: dict) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        spec["repo_id"], revision=spec["revision"], allow_patterns=spec["allow_patterns"]
    )


def main() -> None:
    argparse.ArgumentParser(description="Download the pinned pipeline models.").parse_args()
    for spec in (SIGLIP, SMOLLM2_TOKENIZER):
        print(f"{spec['repo_id']}@{spec['revision'][:8]} -> {fetch(spec)}")


if __name__ == "__main__":
    main()

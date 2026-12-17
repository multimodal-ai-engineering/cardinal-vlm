"""Exact and perceptual hashes. sha256 finds identical files; pHash finds near copies."""

import hashlib
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def phash(image) -> str:
    import imagehash

    return str(imagehash.phash(image))

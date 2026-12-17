"""Unit 8, part 2b: storage only. Read the same image bytes in shuffled order, no decoding.

(a) one file per image: open() and read() each file
(b) Lance: read_blobs on the images table, 16 row indices per call (one batch)
Both get one untimed warm-up pass so both read from the OS page cache.
"""

import random
import time
from pathlib import Path

import lance

ds = lance.dataset("data/lance/images.lance")
n = ds.count_rows()
folder = Path("data/bench/raw_files")
if not folder.exists():
    folder.mkdir(parents=True)
    for i, (_, data) in enumerate(ds.read_blobs("image", indices=list(range(n)), preserve_order=True)):
        (folder / f"{i:06d}.jpg").write_bytes(data)

order = list(range(n))
random.Random(0).shuffle(order)
batches = [order[i : i + 16] for i in range(0, n, 16)]


def read_files():
    return sum(len((folder / f"{i:06d}.jpg").read_bytes()) for i in order)


def read_lance():
    return sum(len(d) for b in batches for _, d in ds.read_blobs("image", indices=b, preserve_order=True))


for name, fn in [("files", read_files), ("lance", read_lance)]:
    fn()  # warm-up
    times = []
    for _ in range(3):
        t = time.perf_counter(); total = fn(); times.append(time.perf_counter() - t)
    best = min(times)
    print(f"{name:6s} {n / best:8.0f} images/s  {total / best / 1e6:7.1f} MB/s  (best of 3, {n} images)")

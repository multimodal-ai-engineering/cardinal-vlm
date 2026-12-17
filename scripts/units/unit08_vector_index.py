"""Unit 8, part 3: semantic near-duplicates by brute force vs. a Lance vector index.

Embeddings are the SigLIP image embeddings the score stage stored (L2-normalized,
so dot product = cosine). LanceDB tables use this same Lance index format.
"""

import shutil
import time

import lance
import numpy as np
import pyarrow as pa

import os
THRESHOLD, K = float(os.environ.get("THRESHOLD", 0.85)), 10
src = lance.dataset("data/lance/sample.lance", version="scored")
t = src.to_table(columns=["id", "embedding"], filter="embedding IS NOT NULL")
ids = t["id"].to_pylist()
emb = np.stack(t["embedding"].to_numpy(zero_copy_only=False)).astype(np.float32)
n = len(ids)
print(f"{n} rows with embeddings, dim {emb.shape[1]}")

# (a) Brute force: every pair. n^2 / 2 cosines.
t0 = time.perf_counter()
sims = emb @ emb.T
i, j = np.where(np.triu(sims, k=1) > THRESHOLD)
brute_pairs = {(ids[a], ids[b]) for a, b in zip(i, j)}
brute_s = time.perf_counter() - t0
print(f"brute force : {n * (n - 1) // 2:>9,} pairs compared in {brute_s * 1000:7.1f} ms -> {len(brute_pairs)} pairs above {THRESHOLD}")

# (b) Index: build once, then ask each row for its K nearest neighbors.
uri = "data/lance/unit08_embeddings.lance"
shutil.rmtree(uri, ignore_errors=True)
ds = lance.write_dataset(t, uri)
t0 = time.perf_counter()
ds.create_index("embedding", index_type="IVF_HNSW_SQ", metric="cosine", num_partitions=4)
build_s = time.perf_counter() - t0
t0 = time.perf_counter()
index_pairs = set()
for a in range(n):
    hits = ds.to_table(columns=["id", "_distance"], nearest={"column": "embedding", "q": emb[a], "k": K, "nprobes": 2},
                       with_row_id=False)
    for hit_id, dist in zip(hits["id"].to_pylist(), hits["_distance"].to_pylist()):
        if hit_id != ids[a] and 1 - dist > THRESHOLD:  # cosine distance = 1 - cosine
            index_pairs.add(tuple(sorted((ids[a], hit_id))))
query_s = time.perf_counter() - t0
brute_sorted = {tuple(sorted(p)) for p in brute_pairs}
recall = len(index_pairs & brute_sorted) / max(1, len(brute_sorted))
print(f"index build : {build_s * 1000:7.1f} ms; {n} queries x top-{K} in {query_s * 1000:7.1f} ms "
      f"-> {len(index_pairs)} pairs, recall {recall:.0%} of brute force")

# Scale: brute force grows with n^2, index queries with about n log n.
full = 240_000
print(f"\nat {full:,} rows: brute force compares {full * (full - 1) // 2:,} pairs "
      f"({(full / n) ** 2:,.0f}x this sample's work); index queries grow ~{full / n:,.0f}x")

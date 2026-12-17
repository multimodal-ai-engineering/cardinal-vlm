"""Unit 8, part 1: Lance versions and tags on the pipeline's sample table."""

import lance

URI = "data/lance/sample.lance"
ds = lance.dataset(URI)

# Every stage wrote a new version and tagged it. Sort the tags by version.
tags = sorted(ds.tags.list().items(), key=lambda kv: kv[1]["version"])
print(f"{'version':>7}  {'tag':<20} rows")
for name, info in tags:
    rows = lance.dataset(URI, version=name).count_rows()  # open the table as it was at that tag
    print(f"{info['version']:>7}  {name:<20} {rows}")

# Time travel: open the table before dedup and after, and diff the ids.
before = lance.dataset(URI, version="validated")
after = lance.dataset(URI, version="deduped")
ids_before = set(before.to_table(columns=["id"])["id"].to_pylist())
ids_after = set(after.to_table(columns=["id"])["id"].to_pylist())
gone = sorted(ids_before - ids_after)
print(f"\nvalidated -> deduped: {len(ids_before)} -> {len(ids_after)} rows; removed {len(gone)}")
removed = before.to_table(columns=["id", "source", "sha256"], filter=f"id IN ({', '.join(repr(i) for i in gone)})")
for row in removed.to_pylist()[:5]:
    print(f"  {row['id']:<28} {row['source']:<10} sha256 {row['sha256'][:12]}...")
print(f"\nlatest version {ds.version}; older versions stay readable until cleaned up")

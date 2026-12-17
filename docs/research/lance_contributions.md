# Lance contributions from Cardinal

Research date: 2026-12-03. Read-only. Nothing was posted upstream.

Cardinal pins pylance 14.0.3. The latest stable release is 15.0.0 (2026-11-30); 16.0.0 is in beta.
The repository moved from `lancedb/lance` to `lance-format/lance` (GitHub redirects the old name).
Cardinal pins `lancedb==0.41.0` but no Cardinal code imports `lancedb`, so every candidate below targets `lance-format/lance`.

Repro scripts (kept outside the repo, in a local scratch folder):
`old_version_writes.py`, `blob_bench.py`, `torch_blob.py`, `tags.py`.
Each ran under 14.0.3 (Cardinal venv) and 15.0.0 (a throwaway venv in the same folder).

## Ranking

| Rank | Contribution | Form | Hours | Acceptance |
|---|---|---|---|---|
| 1 | Document what happens when you write from an older version | docs PR | 2-3 | high |
| 2 | `lance.torch` LanceDataset: read blob columns as bytes with `read_blobs` | issue, then code PR | 5-8 | medium-high |
| 3 | Pin the dataset version in the CLIP and LLM training examples | docs PR | 1-2 | medium-high |
| 4 | Tag create-or-update for re-runnable pipelines | issue first | 0.5 (issue), 6-10 (code) | low-medium |

## 1. Writes from an older version commit on top of the latest version

**What.** A dataset opened at an old version (`lance.dataset(uri, version=...)` or `checkout_version`) still accepts `delete`, `update`, `merge_insert` and appends.
The write does not branch from the old version. Lance treats the old version as the transaction's `read_version`, assumes newer versions came from a concurrent writer, and rebases onto the latest version if the operations are compatible.
If they are not compatible it raises.
The user guide does not say this. The tags and branches page and the versioning quickstart show how to check out an old version, but not what a write from it does.

**Evidence in Cardinal.**
- `pipeline/lance_io.py:33-37`: "a delete committed from an old, checked-out version is rebased onto the latest version". Every stage overwrites instead of deleting for this reason.
- `cardinal/store.py:132` calls `dataset.update` on the latest version, which is safe.

**Repro** (`old_version_writes.py`). v1 holds x = 0..9, tagged `raw`. A second commit lands, then a write is made from a handle opened at `raw`. Same results on 14.0.3 and 15.0.0:

| Commit in between | Write from the v1 handle | Result |
|---|---|---|
| delete x >= 8 | delete x < 3 | v3 = 3..7. Both deletes applied. |
| append 50, 51 | delete x < 3 | v3 = 3..9, 50, 51 |
| overwrite | delete x < 3 | `OSError: Incompatible transaction ... concurrent transaction Overwrite at version 2` |
| delete x >= 8 | update x < 3 | v3 = 3..7, 1000..1002 |
| delete x >= 8 | `write_dataset(..., ds_v1, mode="append")` | v3 = 0..7, 77 |
| delete x >= 8 | `add_columns` | `CommitConflictError: ... preempted by concurrent transaction Delete` |
| delete x >= 8 | `merge_insert` insert-if-missing [9, 42] | v3 = 0..7, 42. Row 9 counts as matched in v1, so it is not re-inserted. |

The old handle itself moves to the new latest version after `delete` and `update` (`old.version` becomes 3).

A side note for Cardinal: the docstring at `pipeline/lance_io.py:33-37` is only half right. A delete from an old tag is rebased when the commits in between are compatible. Cardinal's stages overwrite, and after an overwrite the delete raises instead. The decision to overwrite still holds.

**Upstream status.**
- Intended behavior. In [#3430](https://github.com/lance-format/lance/issues/3430) (closed 2025-02) a maintainer explains that `read_version` is for conflict resolution, newer versions are assumed to come from concurrent writers, and you should `restore()` first to build on an old version.
- [#3147](https://github.com/lance-format/lance/issues/3147) "Prevent writes to historical dataset versions" was closed as not planned (2026-06, closed by a bot). A code change that blocks these writes is unlikely to be accepted.
- [#8699](https://github.com/lance-format/lance/issues/8699) and open PR [#11021](https://github.com/lance-format/lance/pull/11021) add a strict expected-head commit mode, exposed only on `LanceDataset.commit(expected_latest_version=...)`. It does not change `delete` or `update`.
- The format spec (`docs/src/format/table/transaction.md`) describes `read_version` and rebasing. The user guide (`docs/src/guide/tags_and_branches.md`, `docs/src/quickstart/versioning.md`, `docs/src/guide/read_and_write.md`) does not. The `checkout_version`, `delete` and `update` docstrings do not either.
- Branches (`create_branch`) and `restore()` exist in 14.0.3 and 15.0.0 and are the right tools.

**Outline of the PR.** Add a section "Write from an older version" to `docs/src/guide/tags_and_branches.md`, with a short pointer from the versioning quickstart:
- A write from a checked-out version commits on top of the latest version of that branch. Compatible changes in between are kept; incompatible ones (for example an overwrite) raise a conflict.
- To build on an old version: `ds.create_branch("rerun", "raw")` and write to the branch, or `ds.checkout_version("raw").restore()` and then write.
- A three-line Python example of each, plus the conflict case. Optionally a one-line note in the `checkout_version` docstring.

**Form.** Docs PR, title `docs: explain writes from a checked-out older version`. Link #3430. No issue needed first.

**Why it should be accepted.** Small, user-facing, consistent with what maintainers already said in #3430, and it points to the branch feature they recently built. The team merges small docs PRs from outside contributors within days.

## 2. `lance.torch` LanceDataset: read blob columns as bytes

**What.** `lance.torch.data.LanceDataset` reads blob columns with `take_blobs`, which returns one `BlobFile` handle per row. The default `to_tensor_fn` then raises `NotImplementedError: Need user-provided "to_tensor_fn" for Blob files`.
The `read_blobs` docstring says to use `read_blobs` "for training loaders, batch preprocessing, and other workflows that need complete blob bytes".
The proposal: a named argument that makes the loader call `self.dataset.read_blobs(col, ids=row_ids, preserve_order=True)` and pass `bytes` (or `None` for null) to `to_tensor_fn`. Default stays `BlobFile`, so no existing user breaks.

**Evidence in Cardinal.**
- `pipeline/load.py:13-17` and `pipeline/lance_io.py:223`: Cardinal writes its own Dataset with one `read_blobs` per batch instead of using `lance.torch`, because images are whole payloads.
- `pipeline/load.py:85-88`: the loader also needs version pinning and a second table, which `lance.torch` does not cover. So Cardinal would not switch, but the bytes path is the general gap.

**Measurements** (`blob_bench.py`, M3 laptop, local disk, warm cache; 30 random batches of 64 blobs of 50 KB, 4 fragments, median of 5):

| pylance | `take_blobs` + `read()` | `read_blobs` |
|---|---|---|
| 14.0.3 | 81 ms | 29 ms |
| 15.0.0 | 73 ms | 33 ms |

About 2.2-2.8x on local disk. Object storage is not measured; the gap is likely larger there because `take_blobs` reads per handle (see closed [#8831](https://github.com/lance-format/lance/issues/8831)).

`torch_blob.py` also shows that in 14.0.3 `lance.torch.LanceDataset` does not detect Blob v2 columns and yields the raw descriptor struct. 15.0.0 fixes that ([#10951](https://github.com/lance-format/lance/pull/10951), merged 2026-11-15) by routing v2 columns through `take_blobs`.

**Upstream status.** No issue or PR asks for `read_blobs` in `lance.torch`. Searched "torch read_blobs", "LanceDataset take_blobs torch", "to_tensor_fn blob". Open PR [#10336](https://github.com/lance-format/lance/pull/10336) adds `open_blob_files` for descriptor handles; it does not touch `lance.torch`. Closed [#6178](https://github.com/lance-format/lance/issues/6178) added coalesced blob reads, which `read_blobs` uses.

**Outline.**
- `python/python/lance/torch/data.py`, in `LanceDataset.__init__` add a named argument, for example `blob_read: Literal["file", "bytes"] = "file"`. In `__iter__` (the `use_blob_api` branch, around line 497) call `read_blobs(..., ids=row_ids, preserve_order=True)` when it is `"bytes"`.
- Teach `_to_tensor` to leave a list of `bytes` alone or raise a clearer error naming the new option.
- Tests in `python/tests/torch_tests/test_data.py` next to `test_blob_v2_api`: v1 and v2 columns, nulls, empty blobs, filter, fragment sharding, row alignment.
- Building the Rust extension (`make install` in `python/`) takes a long time; budget for it.

**Form.** Issue first with label `performance` or `feature` (title `perf: lance.torch LanceDataset reads blobs one handle per row`), with the benchmark. Then a code PR `feat(torch): read blob columns as bytes with read_blobs`.

**Why it should be accepted.** It follows the library's own docstring advice, adds no new concept, and keeps the default. The repo's `python/AGENTS.md` asks for named arguments on existing methods, which this does. Risk: maintainers may prefer making bytes the default, or doing it inside #10336's stack.

## 3. Pin the dataset version in the training examples

**What.** `docs/src/examples/python/clip_training.md:88-94` and `llm_training.md:68-76` compute `__len__` from `lance.dataset(path)` at construction and open the latest version again lazily in each worker. If the dataset gets a new version in between (an append, an overwrite, a curation step), workers read a different snapshot than the one `__len__` came from. `read_blobs(indices=...)` positions are "stable within that snapshot" (`docs/src/guide/blob.md:507`), so a moved snapshot means wrong or out-of-range rows.

**Evidence in Cardinal.** `pipeline/load.py:85-88` opens the packed table at a tag and the images table at the version recorded in the packed rows. `pipeline/lance_io.py:207-225` (`ImageStore`) pins one version for the same reason. Run metadata records tag and version (`pipeline/load.py` `run()`, `input_version` and `input_tag`).

**Upstream status.** [#2030](https://github.com/lance-format/lance/issues/2030) (multimodal training examples) was closed 2026-07 as covered by `clip_training.md` and `flickr8k_dataset_creation.md`. Those already use Blob v2, `read_blobs` and `__getitems__`. Neither pins a version. No issue or PR on this.

**Outline.** In both examples: resolve `version = lance.dataset(path, version=tag_or_none).version` once in `__init__`, store it, and open `lance.dataset(path, version=self.version)` in `_get_ds`. One paragraph on why, with a link to the tags guide, and a line suggesting the training run log the version.

**Form.** Docs PR, `docs(examples): pin the dataset version in the training loaders`.

**Why it should be accepted.** A few lines, a real correctness point, and it reuses the tags feature. It could be folded into PR 1, but separate PRs are easier to review.

A larger "staged curation with tagged versions" example (images stored once keyed by sha256, metadata-only stage tables, packed rows) was considered. The maintainer comment on #2030 asks for runnable acceptance criteria, and the existing examples cover most of the reading side. Not recommended now.

## 4. Tag create-or-update

**What.** `tags.create` raises if the tag exists and `tags.update` raises if it does not. A re-runnable pipeline has to list first, which is two calls and not atomic. Both errors are `ValueError`, told apart only by message text (`Ref conflict error: tag a already exists` vs `Ref not found error: tag nope does not exist`). Same on 14.0.3 and 15.0.0 (`tags.py`).

**Evidence in Cardinal.** `pipeline/lance_io.py:148-152` (`set_tag`) and the note at line 30. `cardinal/store.py:111,153` and `cardinal/query.py:42` avoid the problem with timestamped tag names.

**Upstream status.** [#2742](https://github.com/lance-format/lance/issues/2742) added `tags.update` (closed). 15.0.0 adds `tags.get`. No create-or-update or `exist_ok` option. The tags guide now describes tag locking and conflicts, which makes a single atomic call more useful than list-then-create, but it means the change belongs in Rust (`python/AGENTS.md`: keep bindings thin) and would touch Python and Java.

**Form.** Feature issue `feature: create a tag or move it if it exists`, asking whether maintainers want `tags.create(..., replace=True)` or typed errors. Implement only if they agree.

**Why lower.** The user-side workaround is three lines. It adds API surface across three SDKs.

## Considered and dropped

- Fork safety with DataLoader workers (`train/train.py:419-421`): already documented in `docs/src/integrations/pytorch.md` and `llm_training.md`.
- Lookup by sha256 key (`ImageStore` builds a dict): a scalar index plus `IN` filter exists; the comment in `lance_io.py` explains the choice. Not a Lance gap.
- Blob v2 detection in `lance.torch`: fixed in 15.0.0 by #10951.
- Lance vs image-folder loader parity (`runs/pipeline/load/bench.json`, 40.7 vs 38.0 samples/s): JPEG decode dominates both. Raw reads were 3.2x faster on Lance. Not an issue.
- `lancedb`: not used by Cardinal code.

## Contribution process (lance-format/lance)

- Guides: `CONTRIBUTING.md`, `docs/src/community/contributing.md`, `docs/CONTRIBUTING.md`, `python/CONTRIBUTING.md`, and `AGENTS.md` / `python/AGENTS.md`.
- Workflow: fork, branch, PR to `lance-format/lance` `main`. Search for duplicate PRs first.
- PR titles and bodies must follow Conventional Commits (`docs:`, `feat:`, `fix:`, `perf:`); `.github/workflows/pr-title.yml` enforces it with commitlint.
- No CLA or DCO for contributors. `docs/src/community/maintainers.md` requires a CLA only for maintainers who get write access.
- New `.py` and `.rs` files need the license header (`license-header-check.yml`).
- Python changes: `uv run make lint` from `python/`; tests with `uv run pytest`. Add tests to existing `test_{module}.py` files.
- Issues: templates for bug, feature and performance; use a title prefix (`bug:`, `feature:`, `perf:`).
- Large designs: start a GitHub Discussion first. Format spec changes go through a PMC vote.
- Docs: MkDocs site in `docs/` (`make serve`). Guides in `docs/src/guide/`, examples in `docs/src/examples/python/` with nav in `.pages`, quickstarts in `docs/src/quickstart/` whose code lives in `docs/snippets/quickstart/` with recorded outputs, checked by `docs-snippets.yml`. Python API reference is built in the separate `lance-format/lance-python-doc` repo from docstrings.
- Support: Discord, linked from `CONTRIBUTING.md`.


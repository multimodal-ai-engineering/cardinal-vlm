"""Stage 7: pack.

Reads each variant tag of the sample dataset, writes training-ready rows to
`pack.packed_uri`, one tagged version per variant (`packed_<variant>`).

One sample is one image plus its text:

    [image placeholder x image_tokens] Question: <prompt>\\nAnswer: <answer>\\n ... <eos>

Stage 3 adds two kinds of samples:
- Tiled images. With a `tiling` block in the config, rows whose `source` is in
  `tiling.sources` (documents, charts, tables, text in images) get a grid of
  up to 3 x 3 tiles plus a global view, chosen from the row's stored width and
  height (model/tiling.py). The image part becomes markers and placeholders:
  "<row_1_col_1>[P x 49]...\\n<global-img>[P x 49]". Every other row keeps the
  single view. The grid is stored per image (`tile_rows`, `tile_cols`), so the
  loader cuts the same views without deciding again.
- Text-only rows: a row with no image (`sha256` null) and its turns in `qa`.
  Its samples have no placeholders, no image offset and no image key.

- Caption rows give `captions_per_image` samples (null: every caption), each
  with the caption prompt.
- Rows with QA turns (Track A, stage 2) give one sample: the caption turn if
  the row has a caption, then every QA turn.
- `caption_prompts` (optional) is a list of prompts. Each row gets one,
  chosen by a hash of its id, so a re-run picks the same prompt.
- With `shuffle_turns: true` (configs/track_a.yaml) the turns of each
  sample are shuffled, seeded by the row id. scenes.make_qa always puts the
  counting and letter questions first, so without shuffling a color
  question would never follow the image directly, and eval asks each
  question that way (eval/track_a_eval.py).
- `tokenizer` picks the tokenizer: `smollm2` (default, Track B) or
  `track_a_words` (track_a/tokenizer.py).
- `loss_mask` is 1 on answer tokens, the newline that ends each answer and
  the final <eos>; 0 on image placeholders, prompts and padding.
- Image placeholders use `image_token_id` (-200, as in LLaVA). The model
  swaps them for connector outputs, so the id never reaches the embedding
  table. The count stays a config value: 49 for Track B (196 SigLIP patches
  after a 2x pixel shuffle).

Segments are tokenized separately and concatenated, so the mask boundary is
exact. A BPE merge across a boundary is lost; that costs a token at most.

Packing is first-fit decreasing into rows of `seq_len` tokens, with a tree
over the bins' free space so the first bin that fits is found in O(log n). A sample is
never split across rows, because an image's placeholders must stay with its
text. Samples longer than `seq_len` are dropped and counted (`too_long`).

Each packed row keeps references, not bytes: the row ids in the variant and
the sha256 key of each image, which stage 8 looks up in the images table.

    uv run python -m pipeline.pack --config configs/pipeline.yaml
"""

import argparse
import json
import random
import time
import zlib

import lance
import pyarrow as pa

from model import tiling
from pipeline import models
from pipeline.common import load_config, removal, write_stats
from pipeline.lance_io import ImageStore, read_rows, write_plain_table

STAGE = "pack"


def load_tokenizer(name: str = "smollm2"):
    if name == "track_a_words":
        from track_a.tokenizer import SceneTokenizer

        return SceneTokenizer()
    if name != "smollm2":
        raise ValueError(f"unknown tokenizer {name!r}")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        models.local_path(models.SMOLLM2_TOKENIZER), local_files_only=True
    )


def tokenizer_name(pcfg: dict) -> str:
    name = pcfg.get("tokenizer", "smollm2")
    if name == "smollm2":
        return f"{models.SMOLLM2_TOKENIZER['repo_id']}@{models.SMOLLM2_TOKENIZER['revision']}"
    return name


def packed_schema(seq_len: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("input_ids", pa.list_(pa.int32(), seq_len)),
            pa.field("loss_mask", pa.list_(pa.uint8(), seq_len)),
            pa.field("sample_starts", pa.list_(pa.int32())),  # token offset of each sample
            pa.field("image_offsets", pa.list_(pa.int32())),  # first placeholder of each image
            pa.field("image_ids", pa.list_(pa.string())),  # row ids in the variant
            pa.field("image_sha256", pa.list_(pa.string())),  # keys into the images table
            # Tile grid of each image; 1 x 1 is the single view (model/tiling.py).
            pa.field("tile_rows", pa.list_(pa.int32())),
            pa.field("tile_cols", pa.list_(pa.int32())),
            pa.field("n_views", pa.int32()),  # encoder inputs in this row
            pa.field("n_tokens", pa.int32()),  # non-padding tokens
            pa.field("n_answer_tokens", pa.int32()),
            pa.field("variant", pa.string()),
            pa.field("source_version", pa.int64()),  # version of dataset_uri the rows come from
            pa.field("images_version", pa.int64()),  # version of images_uri the keys point at
        ]
    )


# ---------------------------------------------------------------------------
# Samples
# ---------------------------------------------------------------------------


def caption_prompt(row: dict, pcfg: dict) -> str:
    """One of `caption_prompts` (if set) chosen by a hash of the row id, else `caption_prompt`."""
    prompts = pcfg.get("caption_prompts") or [pcfg["caption_prompt"]]
    return prompts[zlib.crc32(row["id"].encode()) % len(prompts)]


def conversations(qa: list[list[str]], max_turns: int) -> list[list[tuple[str, str]]]:
    """Split turns into conversations: per group (third element), in order, at most
    `max_turns` each, sizes as even as possible (7 turns -> 4 + 3, not 5 + 2)."""
    groups: dict[str, list[tuple[str, str]]] = {}
    for turn in qa:
        groups.setdefault(turn[2] if len(turn) > 2 else "", []).append((turn[0], turn[1]))
    out = []
    for turns in groups.values():
        k = -(-len(turns) // max_turns)
        bounds = [round(i * len(turns) / k) for i in range(k + 1)]
        out += [turns[bounds[i] : bounds[i + 1]] for i in range(k)]
    return out


def turns_for(row: dict, pcfg: dict) -> list[list[tuple[str, str]]]:
    """Each inner list is one sample: (question, answer) turns about one image.

    Rows without a caption (stage-2 QA rows) get no caption turn. With
    `conversation_max_turns` set (broadened stage 2), a row's turns become
    several conversations (see `conversations`); the caption turn opens the
    first one.
    """
    prompt = caption_prompt(row, pcfg)
    qa = json.loads(row["qa"] or "[]")
    if qa:
        caption_turn = [(prompt, row["text"])] if row["text"] else []
        if pcfg.get("conversation_max_turns"):
            convs = conversations(qa, pcfg["conversation_max_turns"])
            return [caption_turn + convs[0]] + convs[1:]
        turns = caption_turn + [(t[0], t[1]) for t in qa]
        if pcfg.get("shuffle_turns"):
            # A string seed is hashed with sha512, so the order is the same on
            # every machine and every run (unlike hash(), which is salted).
            random.Random(row["id"]).shuffle(turns)
        return [turns]
    captions = (row["captions"] or [row["text"]])[: pcfg["captions_per_image"]]
    return [[(prompt, c)] for c in captions]


def encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def grid_for(row: dict, pcfg: dict) -> tuple[int, int] | None:
    """The tile grid of the row's image: None for a text-only row, 1 x 1 unless
    the row's source is in `tiling.sources`.

    Tiling costs up to 10 views and 580 tokens per image (v0.3: 10 views and
    ~736 tokens), so only sources where small text decides the answer get it;
    photos keep one view.
    """
    if not row.get("sha256"):
        return None
    tcfg = pcfg.get("tiling")
    if not tcfg or row["source"] not in tcfg["sources"]:
        return (1, 1)
    return tiling.grid_for(row["width"], row["height"], tcfg)


def tokenize_sample(
    turns: list[tuple[str, str]], tokenizer, pcfg: dict, grid: tuple[int, int] | None = (1, 1)
) -> tuple[list, list]:
    """Ids and loss mask of one sample. `grid` None means no image (text-only)."""
    ids, mask = [], []
    if grid is not None:
        ids, _ = tiling.image_token_ids(
            grid, lambda t: encode(tokenizer, t), pcfg["image_tokens"], pcfg["image_token_id"]
        )
        mask = [0] * len(ids)  # placeholders and tile markers are never targets
    for question, answer in turns:
        prompt = encode(tokenizer, f"Question: {question}\nAnswer:")
        reply = encode(tokenizer, f" {answer}")
        newline = encode(tokenizer, "\n")
        ids += prompt + reply + newline
        # The newline ends the answer, so it is scored: the model learns where
        # an answer stops (Track A eval had to cut captions at the first period).
        mask += [0] * len(prompt) + [1] * len(reply) + [1] * len(newline)
    ids.append(tokenizer.eos_token_id)
    mask.append(1)
    return ids, mask


def build_samples(rows: list[dict], tokenizer, pcfg: dict) -> list[dict]:
    samples = []
    for row in rows:
        grid = grid_for(row, pcfg)
        for turns in turns_for(row, pcfg):
            ids, mask = tokenize_sample(turns, tokenizer, pcfg, grid)
            samples.append({"row": row, "ids": ids, "mask": mask, "grid": grid})
    return samples


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


def first_fit_decreasing(lengths: list[int], capacity: int) -> list[list[int]]:
    """Bins of sample indices. Longest first, each into the first bin it fits.

    `tree` is a max-tree over the free space of n bins (n = number of
    samples, enough for one sample per bin). Unopened bins have full
    capacity and sit after the opened ones, so "the first bin with room"
    is either an open bin or the next new one, as in the plain scan.
    """
    n = len(lengths)
    size = 1
    while size < max(n, 1):
        size *= 2
    tree = [0] * (2 * size)  # leaves at size..2*size-1
    for b in range(n):
        tree[size + b] = capacity
    for node in range(size - 1, 0, -1):
        tree[node] = max(tree[2 * node], tree[2 * node + 1])

    bins: list[list[int]] = []
    for i in sorted(range(n), key=lambda i: -lengths[i]):
        node = 1  # walk down to the leftmost leaf with enough room
        while node < size:
            node = 2 * node if tree[2 * node] >= lengths[i] else 2 * node + 1
        b = node - size
        if b == len(bins):
            bins.append([])
        bins[b].append(i)
        tree[node] -= lengths[i]
        node //= 2
        while node:
            tree[node] = max(tree[2 * node], tree[2 * node + 1])
            node //= 2
    return bins


def pack_bin(samples: list[dict], pad_id: int, pcfg: dict) -> dict:
    ids, mask, starts, offsets = [], [], [], []
    with_image = [s for s in samples if s["grid"] is not None]
    for s in samples:
        starts.append(len(ids))
        if s["grid"] is not None:
            # The first placeholder; a tiled image starts with a marker.
            offsets.append(len(ids) + s["ids"].index(pcfg["image_token_id"]))
        ids += s["ids"]
        mask += s["mask"]
    n_tokens = len(ids)
    padding = pcfg["seq_len"] - n_tokens
    return {
        "input_ids": ids + [pad_id] * padding,
        "loss_mask": mask + [0] * padding,
        "sample_starts": starts,
        "image_offsets": offsets,
        "image_ids": [s["row"]["id"] for s in with_image],
        "image_sha256": [s["row"]["sha256"] for s in with_image],
        "tile_rows": [s["grid"][0] for s in with_image],
        "tile_cols": [s["grid"][1] for s in with_image],
        "n_views": sum(tiling.view_count(s["grid"]) for s in with_image),
        "n_tokens": n_tokens,
        "n_answer_tokens": sum(mask),
    }


def sample_kind(sample: dict) -> str:
    if sample["grid"] is None:
        return "text_only"
    return "single_view" if sample["grid"] == (1, 1) else "tiled"


def count_by(samples: list[dict], key) -> dict:
    counts: dict = {}
    for s in samples:
        counts[key(s)] = counts.get(key(s), 0) + 1
    return dict(sorted(counts.items()))


def pack_variant(
    cfg: dict, variant: str, tokenizer, images_version: int
) -> tuple[dict, list[dict]]:
    pcfg = cfg[STAGE]
    rows, version = read_rows(cfg["dataset_uri"], variant)
    samples = build_samples(rows, tokenizer, pcfg)
    fits = [s for s in samples if len(s["ids"]) <= pcfg["seq_len"]]
    too_long = [s for s in samples if len(s["ids"]) > pcfg["seq_len"]]

    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    bins = first_fit_decreasing([len(s["ids"]) for s in fits], pcfg["seq_len"])
    packed = [pack_bin([fits[i] for i in b], pad_id, pcfg) for b in bins]
    for p in packed:
        p["variant"], p["source_version"], p["images_version"] = variant, version, images_version

    table = pa.Table.from_pylist(packed, schema=packed_schema(pcfg["seq_len"]))
    ds = write_plain_table(table, pcfg["packed_uri"], tag=f"packed_{variant}")
    n_tokens = sum(p["n_tokens"] for p in packed)
    stats = {
        "source_version": version,
        "packed_version": ds.version,
        "packed_tag": f"packed_{variant}",
        "rows_in": len(rows),
        "samples": len(samples),
        "samples_too_long": len(too_long),
        "packed_rows": len(packed),
        "tokens": n_tokens,
        "answer_tokens": sum(p["n_answer_tokens"] for p in packed),
        "fill": round(n_tokens / (len(packed) * pcfg["seq_len"]), 4) if packed else 0.0,
        "views": sum(p["n_views"] for p in packed),
        "samples_by_kind": count_by(fits, sample_kind),
        # Per source, to check the seq_len choice: a source that loses many
        # samples here needs a longer row or shorter conversations.
        "too_long_by_source": count_by(too_long, lambda s: s["row"]["source"]),
    }
    removed = [removal(s["row"], "too_long") for s in too_long]
    return stats, removed


def run(cfg: dict, tokenizer=None) -> dict:
    """`tokenizer` defaults to the pinned SmolLM2 tokenizer; tests pass a tiny local one."""
    start = time.time()
    tokenizer = tokenizer or load_tokenizer(cfg[STAGE].get("tokenizer", "smollm2"))
    images = ImageStore(cfg["images_uri"])
    variants, removed = {}, []
    for variant in cfg[STAGE]["variants"]:
        variants[variant], gone = pack_variant(cfg, variant, tokenizer, images.version)
        removed += gone

    last = cfg[STAGE]["variants"][-1]
    stats = {
        "input_version": lance.dataset(cfg["dataset_uri"], version=last).version,
        "input_tag": last,
        "output_version": variants[last]["packed_version"],
        "output_tag": f"packed_{last}",
        "rows_in": variants[last]["rows_in"],
        "rows_out": variants[last]["packed_rows"],
        "tokenizer": tokenizer_name(cfg[STAGE]),
        "images_version": images.version,
        "variants": variants,
        "seconds": round(time.time() - start, 2),
    }
    return write_stats(cfg, STAGE, stats, removed, images)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 7: tokenize and pack each variant.")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    stats = run(load_config(parser.parse_args().config))
    for variant, v in stats["variants"].items():
        print(
            f"pack {variant}: {v['samples']} samples -> {v['packed_rows']} rows, "
            f"fill {v['fill']:.1%}, too long {v['samples_too_long']}"
        )


if __name__ == "__main__":
    main()

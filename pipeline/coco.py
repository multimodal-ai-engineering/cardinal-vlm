"""COCO 2017 captions: license filter, sampling and image download.

Maintainer rule (LICENSES.md): keep only images licensed CC BY, CC BY-SA,
"No known copyright restrictions" or "United States Government Work".
Every NC and ND image is excluded.

The annotation zip is fetched once by `make coco` into data/coco/ (gitignored).
Images are fetched one by one from each image's `coco_url`, and only for the
sample, so the full 18 GB train zip is never downloaded.

    uv run python -m pipeline.coco --config configs/pipeline.yaml \
        --counts docs/research/coco_license_counts.md
"""

import argparse
import json
import random
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from pipeline.common import load_config

# COCO license ids (from the `licenses` list in the annotation files):
# 1 BY-NC-SA, 2 BY-NC, 3 BY-NC-ND, 4 BY, 5 BY-SA, 6 BY-ND,
# 7 No known copyright restrictions, 8 United States Government Work.
ALLOWED_LICENSE_IDS = frozenset({4, 5, 7, 8})

LICENSE_SHORT_NAMES = {
    1: "CC BY-NC-SA 2.0",
    2: "CC BY-NC 2.0",
    3: "CC BY-NC-ND 2.0",
    4: "CC BY 2.0",
    5: "CC BY-SA 2.0",
    6: "CC BY-ND 2.0",
    7: "No known copyright restrictions",
    8: "United States Government Work",
}


@cache
def load_annotations(path: str) -> dict:
    """Load a captions_*.json file. Cached: several stages read the same file."""
    with open(path) as f:
        return json.load(f)


def captions_by_image(annotations: dict) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for a in annotations["annotations"]:
        out.setdefault(a["image_id"], []).append(a["caption"].strip())
    return out


def license_urls(annotations: dict) -> dict[int, str]:
    return {lic["id"]: lic["url"] for lic in annotations["licenses"]}


def permissive_images(annotations: dict, allowed: frozenset = ALLOWED_LICENSE_IDS) -> list[dict]:
    images = [im for im in annotations["images"] if im["license"] in allowed]
    return sorted(images, key=lambda im: im["id"])


def sample_images(images: list[dict], k: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    picked = rng.sample(images, min(k, len(images)))
    return sorted(picked, key=lambda im: im["id"])


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download_one(url: str, dest: Path, timeout: float = 30.0) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    tmp = dest.with_suffix(".part")
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                tmp.write_bytes(resp.read())
            tmp.rename(dest)
            return True
        except OSError:
            continue
    return False


def download_images(images: list[dict], dest_dir: Path, workers: int) -> list[dict]:
    """Fetch each image's coco_url into dest_dir. Returns the images that arrived."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    targets = [(im["coco_url"], dest_dir / im["file_name"]) for im in images]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ok = list(pool.map(lambda t: download_one(*t), targets))
    missing = sum(not x for x in ok)
    if missing:
        print(f"warning: {missing} of {len(images)} images failed to download")
    return [im for im, good in zip(images, ok) if good]


def fetch_sample(coco_cfg: dict, split: str, k: int, seed: int) -> list[dict]:
    """Sample k permissive images of a split, download them, attach captions and bytes."""
    if k <= 0:
        return []
    annotations = load_annotations(coco_cfg[f"{split}_captions"])
    allowed = frozenset(coco_cfg["allowed_license_ids"])
    images = sample_images(permissive_images(annotations, allowed), k, seed)
    image_dir = Path(coco_cfg["dir"]) / f"{split}2017_sample"
    images = download_images(images, image_dir, coco_cfg["download_workers"])
    captions = captions_by_image(annotations)
    urls = license_urls(annotations)
    for im in images:
        im["bytes"] = (image_dir / im["file_name"]).read_bytes()
        im["captions"] = captions.get(im["id"], [])
        im["license_name"] = LICENSE_SHORT_NAMES[im["license"]]
        im["license_url"] = urls[im["license"]]
    return images


# ---------------------------------------------------------------------------
# License counts report
# ---------------------------------------------------------------------------


def license_counts(annotations: dict, allowed: frozenset) -> list[dict]:
    images_per_license = Counter(im["license"] for im in annotations["images"])
    license_of_image = {im["id"]: im["license"] for im in annotations["images"]}
    captions_per_license = Counter(
        license_of_image[a["image_id"]] for a in annotations["annotations"]
    )
    return [
        {
            "id": lic["id"],
            "name": lic["name"],
            "short": LICENSE_SHORT_NAMES[lic["id"]],
            "images": images_per_license[lic["id"]],
            "captions": captions_per_license[lic["id"]],
            "kept": lic["id"] in allowed,
        }
        for lic in annotations["licenses"]
    ]


def counts_table(split: str, rows: list[dict]) -> list[str]:
    lines = [
        f"### {split}",
        "",
        "| License id | License | Images | Captions | Kept |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for r in rows:
        kept = "yes" if r["kept"] else "no"
        lines.append(f"| {r['id']} | {r['short']} | {r['images']:,} | {r['captions']:,} | {kept} |")
    total_im = sum(r["images"] for r in rows)
    total_cap = sum(r["captions"] for r in rows)
    kept_im = sum(r["images"] for r in rows if r["kept"])
    kept_cap = sum(r["captions"] for r in rows if r["kept"])
    lines += [
        "",
        f"- Before filter: {total_im:,} images, {total_cap:,} captions.",
        (
            f"- After filter: {kept_im:,} images ({kept_im / total_im:.1%}), "
            f"{kept_cap:,} captions ({kept_cap / total_cap:.1%})."
        ),
        f"- Excluded: {total_im - kept_im:,} images, {total_cap - kept_cap:,} captions.",
        "",
    ]
    return lines


def write_counts_report(coco_cfg: dict, out_path: str) -> None:
    lines = [
        "# COCO 2017 caption license counts",
        "",
        "Generated by `uv run python -m pipeline.coco --counts`.",
        "Source: `annotations_trainval2017.zip` from images.cocodataset.org.",
        "Annotations are CC BY 4.0. Each image carries its own Flickr license id.",
        "",
        'Maintainer rule: keep CC BY, CC BY-SA, "No known copyright restrictions" and',
        '"United States Government Work". Exclude every NC and ND image.',
        "",
    ]
    allowed = frozenset(coco_cfg["allowed_license_ids"])
    for split in ("train", "val"):
        annotations = load_annotations(coco_cfg[f"{split}_captions"])
        lines += counts_table(f"{split}2017", license_counts(annotations, allowed))
    lines += [
        "val2017 is used only for eval and decontamination, so its license filter",
        "does not decide what we train on. It is listed for reference.",
        "",
    ]
    Path(out_path).write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--counts", required=True, help="markdown file to write")
    args = parser.parse_args()
    write_counts_report(load_config(args.config)["coco"], args.counts)
    print(f"wrote {args.counts}")


if __name__ == "__main__":
    main()

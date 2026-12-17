# Localized Narratives: sources, licenses and counts

Date: 2026-11-25. No images downloaded. Annotation and metadata files used for counting live in `data/` (gitignored):

- `data/localized_narratives/`: caption-only LN files (`coco_train_captions.jsonl`, `coco_val_captions.jsonl`, `open_images_{train_v6,validation,test}_captions.jsonl`), 224 MB.
- `data/openimages/`: `train-images-boxable-with-rotation.csv` and `validation-images-with-rotation.csv`, 639 MB.
- `data/textcaps/TextCaps_0.1_train.json`, 181 MB.
- `data/coco/annotations/captions_{train,val}2017.json` (already present).

Total new downloads: about 1.05 GB.

## 1. The Cauldron `localized_narratives` subset

Source: https://huggingface.co/datasets/HuggingFaceM4/the_cauldron

- Rows: 199,998, one train split, 22.2 GB of parquet (dataset viewer `/size`). That is about 110 KB per row with the image embedded.
- Columns: `images` (list of Image) and `texts` (list of `{user, assistant, source}`). No image id, file name or source dataset column.
- The card's stats table reads "LNarratives | 507,444 | 507,444 | 21,328,731". 507,444 is exactly the Open Images train narrative count on the LN site (below). The card does not explain why the subset has 200k rows.
- Check: I matched the `assistant` text of 400 Cauldron rows (offsets 0, 50,000, 120,000, 199,000; 100 rows each) exactly against every LN caption file. **400 of 400 matched `open_images_train_v6_captions.jsonl`.** None matched COCO, Flickr30k or ADE20k.

Conclusion: the subset is a ~200k sample of the Open Images train narratives. Rows keep no id, but the caption text recovers it. In the LN Open Images train file, 503,047 of 507,444 captions are distinct strings. Only 2,573 strings occur more than once. An exact caption match maps a Cauldron row to an Open Images `ImageID`, which gives the license and author for attribution.

## 2. Google Localized Narratives

Source: https://google.github.io/localized-narratives/

- License: "All the annotations available through this website are released under a CC BY 4.0 license."
- Collection: "We ask annotators to describe an image with their voice while simultaneously hovering their mouse over the region they are describing."
- Transcription: "the final caption text of Localized Narratives is given manually by the annotators." The site uses automatic speech recognition only to align the manual transcription with the mouse trace. No model rewrote the captions, so they pass the human-written rule.

Narratives per split. The site counts are confirmed by `wc -l` on the caption files where downloaded.

| Dataset | Split | Narratives (site) | Counted | Unique images |
| --- | --- | --- | --- | --- |
| Open Images | train | 507,444 | 507,444 | 504,413 |
| Open Images | validation | 41,691 | 41,691 | 41,620 |
| Open Images | test | 126,020 | 126,020 | 125,436 |
| COCO | train2017 | 134,272 | 134,272 | 118,287 |
| COCO | val2017 | 8,573 | 8,573 | 5,000 |
| Flickr30k | train / val / test | 30,546 / 1,009 / 1,023 | not downloaded | |
| ADE20k | train / val | 20,476 / 2,053 | not downloaded | |

Files: `https://storage.googleapis.com/localized-narratives/annotations/<name>`. The full files with mouse traces are large (COCO train: 4 shards of about 1.36 GB each). The `*_captions.jsonl` files hold only `dataset_id`, `image_id`, `annotator_id` and `caption`. Those are enough for stage 1.

Most images have one narrative. Open Images train has 503,632 images with 1 narrative and 781 with 2 to 10.

## 3. Open Images V7 images

Source: https://storage.googleapis.com/openimages/web/factsfigures_v7.html

- "The annotations are licensed by Google LLC under CC BY 4.0 license."
- "The images are listed as having a CC BY 2.0 license."
- Caveat: "while we tried to identify images that are licensed under a Creative Commons Attribution license, we make no representations or warranties regarding the license status of each image and you should verify the license for each image yourself."

Per-image metadata. Source: https://storage.googleapis.com/openimages/web/download_v7.html. The image information CSVs have the columns `ImageID, Subset, OriginalURL, OriginalLandingURL, License, AuthorProfileURL, Author, Title, OriginalSize, OriginalMD5, Thumbnail300KURL, Rotation`.

- Train: `https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv` (638 MB, 1,743,042 images). The full train list `oidv6-train-images-with-labels-with-rotation.csv` is 2.7 GB, so I did not download it.
- Validation: `https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv` (15 MB).

Checked:
- All 504,413 LN Open Images train images are in the boxable train CSV. **All 504,413 have `License = https://creativecommons.org/licenses/by/2.0/`.**
- All 41,620 LN validation images have the same CC BY 2.0 license.
- The test split was not checked.
- Every row has `Author` and `OriginalLandingURL`, which is enough to build an attribution list.

Hosting. Source: https://github.com/cvdfoundation/open-images-dataset
- Bucket: "s3://open-images-dataset". "The total size is 561GB." The sync commands list train (513GB), validation (12GB) and test (36GB).
- "The images are rescaled to have at most 1024 pixels on their longest side, while preserving their original aspect-ratio."
- Size per image: 513 GB / 1.74M ≈ 295 KB for the 1024 px variant. The originals average 2.25 MB (`OriginalSize` over the LN train images). The download page also mentions an optional "Thumbnail300KURL ... with ~300K pixels (~640x480)" hosted on Flickr. These URLs can go dead.
- The bucket is grouped by the first hex character of the image id ("the subset train_x contains all images with ID starting with x"). Single files can be fetched as `s3://open-images-dataset/train/<ImageID>.jpg`.

## 4. Flickr30k and ADE20k images

Flickr30k. Source: https://shannon.cs.illinois.edu/DenotationGraph/
- "We do not own the copyright of the images." "Use of the images must abide by the Flickr Terms of Use." The images are offered "for researchers and educators who wish to use the dataset for non-commercial research and/or educational purposes."
- Verdict: **exclude.** The images are non-commercial and research-only, access needs a request form, and the page grants no redistribution.

ADE20k. Source: https://ade20k.csail.mit.edu/terms. The page refused connections from here (ECONNREFUSED). The quotes below come from the search-engine extract of that page and from the GitHub README (github.com/CSAILVision/ADE20K: "The data can be used under the following Terms of Use").
- "MIT, CSAIL does not own the copyright of the images." "Researcher shall use the Database only for non-commercial research and educational purposes." "Researcher may provide research associates and colleagues with access to the Database provided that they first agree to be bound by these terms and conditions."
- Verdict: **exclude.** The terms are non-commercial and allow no public redistribution. ADE20k val is also a CV-Bench eval source.

## 5. COCO part of Localized Narratives

The license of each `coco_train_captions.jsonl` row was looked up in `data/coco/annotations/captions_train2017.json`.

| COCO license id | Narratives |
| --- | --- |
| 1 BY-NC-SA | 37,424 |
| 2 BY-NC | 18,573 |
| 3 BY-NC-ND | 36,525 |
| 4 BY | 22,125 |
| 5 BY-SA | 12,365 |
| 6 BY-ND | 6,712 |
| 7 No known restrictions | 548 |
| 8 US Gov | 0 |

- **Keep set {4,5,7,8}: 35,038 narratives on 30,836 unique images.** These are the same 30,836 images as the filtered COCO Captions set, so they add text but no new images.
- No LN train row uses a val2017 image.
- `coco_val_captions.jsonl` (8,573 narratives) covers exactly the 5,000 val2017 images, which are our caption eval. **Never use it for training.**

## 6. Overlap with our evals

- COCO val2017 and VQAv2 val (val2014). Open Images and COCO are separate datasets, but both were drawn from Flickr. I compared Flickr photo ids, parsed from `OriginalURL` and COCO's `flickr_url`. 22 LN Open Images train images are the same Flickr photo as a COCO val2017 image, and 617 match a COCO train2017 image. val2014 is a subset of train2017 plus val2017, so at most 639 overlap VQAv2 val. Drop all 639 by Flickr id, then run the pHash stage as usual.
- CV-Bench. I read 2,600 of its 2,638 rows through the dataset viewer. Sources: COCO 2017 Validation 805, ADE20K Validation 633, Omni3D Hypersim 400, Omni3D SUN RGB-D 400, Omni3D nuScenes 362. It uses no Open Images. Its COCO part is val2017, which the 22-image drop already covers. ADE20k is excluded from training.
- MMBench dev. "MMBench is collected from multiple sources, including public datasets and Internet." Its sources are not listed per image, so I cannot rule out Open Images. The Cauldron only removed MMBench **test** images. Run pHash against the MMBench dev images before training.
- TextCaps. Source: TextCaps paper, https://ar5iv.labs.arxiv.org/html/2003.12462: "we rely on images from Open Images v3 dataset (CC 2.0 license)" and "we use the same subset of images as in the TextVQA dataset". Train and val images come from the Open Images training set. The annotations are CC BY 4.0 (see `sources.md` section 4a). TextCaps train has 21,953 images and 109,765 captions. **6,653 of its images are also LN Open Images train images.** This is training-to-training overlap, not contamination. Dedupe by `ImageID` so the same image is not counted twice in a balanced sample.

## 7. Recommendation

License-clean pool of human-written LN narratives:

| Part | Narratives | Unique images |
| --- | --- | --- |
| Open Images train (CC BY 2.0 per metadata) | 507,444 | 504,413 |
| Open Images validation (CC BY 2.0 per metadata) | 41,691 | 41,620 |
| COCO train2017, license in {4,5,7,8} | 35,038 | 30,836 (shared with COCO Captions) |
| Total | 584,173 | 576,869 (546,033 new images beyond COCO) |

Excluded: COCO val2017 LN (eval images), COCO LN with license ids 1, 2, 3 and 6, Flickr30k, ADE20k, and Open Images test (license not checked, and there is no need for it).

Sizing for ~400k stage-1 pairs:
- COCO Captions 154,270 + TextCaps 21,953 = 176,223.
- Add all 35,038 COCO LN narratives (no new images): 211,261.
- Add about **189k Open Images narratives at 1 narrative per image**. That gives about 400k pairs. Almost every Open Images image has only one narrative, so keeping more per image adds less than 1%.
- Take the Open Images images from the Cauldron subset. It has 199,998 rows, about 22 GB with images. Map each row to its `ImageID` by exact caption match. Then drop the 639 Flickr-id overlaps with COCO, the 6,653 TextCaps images, and the rows whose caption string is not unique. Each step also fills in the `Author`/`License` attribution columns. That leaves about 192k rows, enough for 189k.
- The alternative is the CVDF bucket at about 295 KB per image, which is about 56 GB for 189k images. That gives more choice, but it is a larger download.

Open for the maintainer:
- Open Images lists CC BY 2.0 for every image but does not verify it. Republishing image bytes needs a per-image attribution file (`ImageID, Author, OriginalLandingURL, License`).
- The Cauldron's own subsampling to 200k is undocumented.

Status: PENDING, maintainer decides.

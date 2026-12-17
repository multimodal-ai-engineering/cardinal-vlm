# Stage-3 training data

Stage 3 fine-tunes the stage-2 Track B checkpoint with image tiling, so the model can read documents, charts and tables. It trains on one stage table, tag `v_stage3_mix`, and its packed version `packed_v_stage3_mix`. All counts below come from the stats files of the runs on 2026-11-30 (`runs/stage3_docs/*/stats.json` and `runs/stage3/*/stats.json` on the Modal Volume `cardinal-data`).

| Part | Rows | Share | Built by |
| --- | ---: | ---: | --- |
| Documents, charts, tables at 672 px | 152,326 | 49.6% | `configs/pipeline_stage3_docs.yaml`, `pipeline/stage3_builders.py`; tag `s3_docs_select` |
| Stage-2 replay (seeded sample of `v_dedup_filter_mix`) | 88,000 | 28.7% | `pipeline/merge3.py` |
| Multiple-choice questions from stage-2 rows | 24,244 | 7.9% | `pipeline/mcq3.py` |
| Text-only instruction rows | 42,500 | 13.8% | `pipeline/text_only.py` |
| **Total** | **307,070** | | `configs/pipeline_stage3.yaml` |

No source is new except those the maintainer approved on 2026-11-30 (TAT-DQA and the text-only list). Licenses: `LICENSES.md`.

## 1. Documents, charts and tables

Images are stored at a 672 px long side, the size the tiler (`model/tiling.py`) shrinks every image to before it chooses a grid of up to 3 x 3 tiles of 224 px. Stage 2 stored 512 px.

Turns ask the model to read. Where a source had only layout turns in stage 2, the builder makes reading turns from the source's own ground truth:
- **DocLayNet:** titles, headers, footers, captions and paragraphs, from the PDF text cells.
- **PubTabNet:** column headers, cell lookups and the table as Markdown.
- **SynthChartNet:** the chart's table as Markdown.
- **QA sources:** every pair, including the value and label reads that stage 2 deferred.

**Legibility.** A turn is kept only if its glyphs are at least 6 px tall on the 672 px grid, where the text size is known. Turns below that go to `data/catalog/stage3/deferred/`.

**Avoiding stage-2 images.** PlotQA avoids the 70,000 charts stage 2 used. SynthChartNet, SynthCodeNet and PubTabNet read parquet files stage 2 did not.

| Source | Built | Left after validate | In `s3_docs_select` |
| --- | ---: | ---: | ---: |
| s3_cauldron_robut_wtq | 38,246 | 26,677 | 26,202 |
| s3_cauldron_tat_qa | 2,199 | 1,067 | 1,058 |
| s3_cauldron_finqa | 5,276 | 1,022 | 1,008 |
| s3_fv_tat_dqa | 1,969 (238 multi-page rows skipped) | 1,969 (248 then removed as exact repeats) | 1,713 |
| s3_cauldron_plotqa | 25,000 | 25,000 | 24,993 |
| s3_fv_mapqa | 12,000 | 12,000 | 11,993 |
| s3_synthchartnet | 25,000 | 24,996 | 24,993 |
| s3_synthcodenet | 6,923 (5,176 deferred) | 5,982 | 5,946 |
| s3_doclaynet | 24,054 (20,946 pages deferred) | 24,054 | 23,683 |
| s3_pubtabnet | 46,887 | 31,008 | 30,737 |

How the counts were reduced:
- **Validate, aspect ratio.** Validate drops images with an aspect ratio above 3, the shape of a 1 x 3 grid. That removed most FinQA and TAT-QA pages (tall page crops) and a third of the WTQ and PubTabNet tables. Raising `validate.max_aspect` would keep them, but those images would be squeezed into three tiles.
- **Dedup.** Dedup removed 436 exact repeats.
- **Decontaminate.** Every row was checked against every eval set by:
  - sha256 of the stored bytes;
  - sha256 of the source file;
  - sha256 and pHash of the source file normalized the way eval images are (512 px). A 672 px copy cannot match an eval image's sha256 otherwise.
  - 13-grams of the questions.

  It removed 18 rows by pHash: 14 ChartQA test, 3 MMBench, 1 TextVQA val.
- **Mixture.** The mixture targets sit just under what each source had left.

## 2. Stage-2 replay

The replay part is 88,000 rows sampled with seed 0 from the 517,746 rows of the broadened stage-2 table. It keeps the stage-2 skills, photos most of all. The rows are already decontaminated. Their images keep stage-2's 512 px. Rendered sources among them are tiled (at most 2 x 2 at 512 px); photos keep one view.

## 3. Multiple-choice questions (derived from approved sources)

The stage-2 model fails lettered multiple-choice questions on format:
- CV-Bench Relation, Depth and Distance sit at the 50% chance level, and it predicts "(B)" 61% of the time.
- On MMBench it has a strong "C" bias.

`pipeline/mcq3.py` builds lettered questions from short-answer turns (at most 3 words) of the stage-2 rows. It adds no new source and no new image. The groups used are VQAv2, CLEVR, CLEVR-Math, TextVQA, PlotQA, MapQA, SynthChartNet, DocLayNet and PubTabNet.

Each row gets one prompt, in one of the two eval formats (`eval/track_b_eval.py`), chosen 50/50 per row:
- **CV-Bench style:** `<question> Select from the following choices.\n(A) x\n(B) y`, answer `(B)`.
- **MMBench style:** `<question>\nA. x\nB. y\nAnswer with the option's letter from the given choices directly.`, answer `B`.

How the options are chosen:
- **Yes/no questions:** 2 options.
- **Counts:** the answer plus nearby numbers.
- **Other questions:** distractors are answers to questions of the same kind (same source group, same first two words).
- **Position:** the correct option's position is uniform over the n options.

The prompts are new text, so the merge ran the 13-gram check against every eval text on them. It dropped 756 of 25,000.

| Options | Rows | Correct letter (A / B / C / D / E / F) |
| ---: | ---: | --- |
| 2 | 13,133 | 6,577 / 6,556 |
| 3 | 4,426 | 1,486 / 1,519 / 1,421 |
| 4 | 4,408 | 1,087 / 1,098 / 1,103 / 1,120 |
| 5 | 1,585 | 311 / 326 / 307 / 335 / 306 |
| 6 | 1,448 | 220 / 245 / 264 / 213 / 250 / 256 |

These counts are before the 13-gram check. After it, the correct-letter totals are A 9,521, B 9,574, C 2,930, D 1,454, E 519, F 246. Within each option count every letter is equally likely. Across all rows A and B are more common, because half the rows have two options (8,239 are yes/no).

By kind: 8,239 yes/no, 4,909 counts, 11,852 other.

## 4. Text-only rows

Sources, licenses and model-output checks are in `docs/research/text_only_sources.md` (maintainer approval 2026-11-30).

| Source | Rows |
| --- | ---: |
| Dolly 15k | 15,011 |
| OASST2, English, top-ranked path | 5,396 |
| HelpSteer2, most helpful response per prompt | 10,680 |
| Aya, English | 3,940 |
| GSM8K train | 7,473 |

MATH was approved but is kept out: its Hub copy is disabled by a DMCA takedown notice.

The rows have `sha256` null and their turns in `qa`. The merge checks them with 13-grams against every eval text, including the ARC-Easy and ARC-Challenge test questions and choices from the text-only forgetting eval. The check dropped one Aya row.

## 5. Packing

`configs/pipeline_stage3.yaml` `pack` (the same tiling settings as `configs/track_b_stage3.yaml`), seq_len 1024. The stats are in `runs/stage3/pack/stats.json`.

| Measure | Value |
| --- | ---: |
| Rows in | 307,070 |
| Samples (conversations of at most 5 turns) | 389,126 |
| Samples by kind: tiled / single view / text-only | 239,672 / 104,975 / 42,133 |
| Samples longer than 1024 tokens, dropped | 2,346 |
| Packed rows | 139,198 (8,700 steps at batch 16) |
| Tokens | 141,608,622 |
| Answer tokens | 22,180,073 |
| Fill | 99.35% |
| Encoder views | 1,606,436 |

The dropped samples by source:
- FinQA 767 of its ~1,000 rows: long questions plus a tiled page.
- HelpSteer2 529, OASST2 267, Dolly 221, Aya 30. Together 1,047 text-only samples, 2.4% of them: below the 5% that would call for seq_len 2048.
- TAT-QA 208, DocLayNet 197, SynthCodeNet 117, robut_wtq 7, PubTabNet 3.

# Stage-3b training data

Stage 3b is a short fine-tune of the stage-3 checkpoint (`track_b_stage3-20261202-102534-s0`) that teaches exact reading of printed text, numbers most of all. On 12 hand-made scans the stage-3 model read the words (store names, cities, "repairs") but invented digits: 312 became 4000, 2041 became 2014010001, 08:15 became 09:00 (`scripts/ood_scans.py`).

It trains on one stage table, tag `v_stage3b_mix`, and its packed version `packed_v_stage3b_mix`. All counts below come from the stats files of the runs on 2026-12-02 (`runs/stage3b_synth/*/stats.json`, `runs/stage3b/*/stats.json` and `runs/modal_driver/build3b.jsonl` on the Modal Volume `cardinal-data`, copied to `runs/modal/stage3b/` by `--step collect3b`).

| Part | Rows | Share | Built by |
| --- | ---: | ---: | --- |
| Synthetic scanned pages | 59,999 | 60.0% | `configs/pipeline_stage3b_synth.yaml`, `pipeline/synth_pages.py`; tag `decontaminated` |
| Replay of `v_stage3_mix`: documents | 19,843 | 19.8% | `pipeline/merge3b.py` |
| Replay: stage-2 rows | 11,463 | 11.5% | |
| Replay: multiple choice | 3,158 | 3.2% | |
| Replay: text-only | 5,536 | 5.5% | |
| **Total** | **99,999** | | `configs/pipeline_stage3b.yaml` |

No new data source. The pages are generated; the fonts are SIL OFL 1.1 or bundled DejaVu (`LICENSES.md`).

## 1. Synthetic scanned pages

`pipeline/synth_pages.py` draws each page from an integer seed. Every value on it is chosen by the code (`pipeline/synth_values.py`), so every answer is known exactly.

**Families.** Training: invoice, receipt, form, memo, letter, timetable, price list, short report with a table. Each family has its own template: blocks of titles, lines, paragraphs, label-value pairs and tables, plus the fields a reader would ask about. Held out of training: shipping label and bank statement (eval only).

**Values.** Names are a common first name and a common last name paired at random. Companies, streets and towns are made-up compositions. Phone numbers are in the 555-0100..0199 fiction block, email domains are example.com/.org/.net. Each page picks one money style ($1,234.50, 1234.50 EUR, £312.00, ...), one date style (2026-03-14, 03/14/2026, 14.03.2026, March 14, 2026, 14 Mar 2026, Mar 14, 2026) and one time style (08:15 or 8:15 AM). IDs use letters without I and O.

**Pages.** Letter and A4 (portrait and landscape), half letter, receipt strips (224-300 px wide, as long as their content, at most 3x their width) and 4x6 labels. Every page is stored with its long side at 672 px, the tiling `max_side`, as stage 3 stores documents.

**Fonts.** 15 font families, all permissive: DejaVu Sans (bundled) and 14 SIL OFL families from google/fonts at a pinned commit, each file checked by sha256 (`configs/pipeline_stage3b_synth.yaml`, `LICENSES.md`). Sans, serif and monospace; receipts and labels prefer monospace.

**Legibility.** The capital height of body text is 8-13 px on the stored page, measured from each font. Stage 3 kept text from 6 px. When a page's content does not fit, the text shrinks toward 8 px, then the template draws fewer rows.

**Scan effects.** Drawn at 2x, then: paper tint (white, cream, gray), a tilt of up to 2 degrees (1 for receipts) in 70% of pages, uneven lighting (a linear falloff of up to 18%), Gaussian blur, a downscale to the stored size, Gaussian noise, grayscale in 30% of pages, and a JPEG pass at quality 35-90.

**Turns** (multi-turn `qa`, two groups, so pack makes two conversations per page):
- `transcribe`: "Transcribe the text on this page." The answer is every line in reading order, top to bottom, the cells of a table row joined by a space. When the sample would pass 1,024 tokens next to the page's image tokens, the prompt becomes "Transcribe the first N lines of text on this page." and the answer the first N lines.
- `fields`: 3-5 questions whose answers are printed values ("What is the total due?" -> "$19,886.35", exactly as printed), numeric kinds first (amounts, counts, dates, times, IDs, phone numbers), with at most one name or text field. Table lookups in both directions: "What is the unit price of Stapler?" and "Which item costs 3.95?". Then multiple-choice questions until the group has 5 turns, in the CV-Bench and MMBench formats of `pipeline/mcq3.py`. Their wrong options are near misses of the printed value: amounts and counts with one digit swapped, changed, repeated or dropped (312.00 -> 321.00, 318.00, 3122.00), dates, times, phone numbers and IDs with one digit swapped or changed in place (08:15 -> 08:51, 08:17). No option is an impossible time or date.

| Build (`runs/modal_driver/build3b.jsonl`) | Value |
| --- | ---: |
| Pages | 60,000 (7,500 per family, seeds 0-59,999) |
| Printed lines | 948,712 (15.8 per page) |
| Lines transcribed | 948,712: every page fit whole; no "first N lines" prompt was needed |
| Field questions | 240,113 (4.0 per page) |
| Multiple-choice questions | 59,529 (1.0 per page) |
| Build time | 12,766 s of chunk time, 40 chunks of 1,500 pages, 1 core each |

## 2. Pipeline and decontamination

The pages went through the standard stages on `configs/pipeline_stage3b_synth.yaml`: ingest, validate, dedup (sha256 only; pHash is for photos), decontaminate (sha256 and pHash against every eval image, 13-grams of every question against every eval text). The merge (`pipeline/merge3b.py`) also checks every answer, the transcriptions included, with 13-grams against every eval text and the ARC test sets.

| Stage | Rows in | Rows out | Removed |
| --- | ---: | ---: | --- |
| ingest | 60,000 | 60,000 | |
| validate | 60,000 | 60,000 | |
| dedup | 60,000 | 60,000 | |
| decontaminate | 60,000 | 59,999 | 1 page by pHash (a form page, mostly white, within distance 4 of a ChartQA test image); 7 question turns in 7 rows by 13-gram (the stage logs the count, not the turns) |
| merge 13-gram check on answers | 59,999 | 59,999 | none |

## 3. Replay

40,000 rows of `v_stage3_mix`, chosen with seed 0 within each part, so each part keeps its stage-3 share.

| Part | In `v_stage3_mix` | Sampled |
| --- | ---: | ---: |
| Documents, charts, tables | 152,326 | 19,843 |
| Stage-2 replay | 88,000 | 11,463 |
| Multiple choice | 24,244 | 3,158 |
| Text-only | 42,500 | 5,536 |

## 4. Packing

`configs/pipeline_stage3b.yaml` `pack` (the same tiling settings as `configs/track_b_stage3b.yaml`, with `s3b_synth_pages` added to the tiled sources), seq_len 1024.

| Measure | Value |
| --- | ---: |
| Rows in | 99,999 |
| Samples (conversations of at most 5 turns) | 170,633 |
| Samples by kind: tiled / single view / text-only | 150,917 / 13,925 / 5,490 |
| Samples longer than 1024 tokens, dropped | 301 (none synthetic: FinQA 94, HelpSteer2 69, OASST2 33, Dolly 30, DocLayNet 27, TAT-QA 25, SynthCodeNet 18, Aya 4, WTQ 1) |
| Packed rows | 111,436 (6,965 steps at batch 16) |
| Tokens | 85,605,009 |
| Answer tokens | 17,079,243 |
| Fill | 75.0% |
| Encoder views | 992,754 |

Fill is lower than stage 3's 99.4%. Each page gives two samples of 400-950 tokens (a 3 x 2 grid is ~400 image tokens), and two of them rarely share a 1,024-token row; the small replay samples fill only part of the gaps. The trainer computes the padding too, so the step count, not the token count, sets the cost.

## 5. Held-out eval set

`--step heldout3b` writes `data/eval/synth_pages/heldout.parquet` on the Volume: 300 pages from seeds 10,000,000-10,000,299 (training used 0-59,999). Odd seeds are shipping labels and bank statements, which training never saw; even seeds are the eight training families. Each page keeps 3 field questions, chosen as for training (numeric first). `eval/track_b_eval.py --task synth_pages` asks them with the page tiled, greedy, and scores exact match after `normalize_exact`: lowercase, no currency symbols or codes, no thousands separators, collapsed whitespace, no trailing punctuation. Decimals count: "312" does not match "312.00".

| Held-out set | Pages | Questions |
| --- | ---: | ---: |
| Training families (seen layouts, new seeds) | 150 | 450 (amount 80, date 73, number 65, id 24, phone 29, time 29, name 32, text 118) |
| Shipping label, bank statement (unseen layouts) | 150 | 450 (amount 96, date 76, number 74, id 54, name 150) |

The 12 hand-made scans stay out of training and out of this set. `scripts/ood_scans.py` renders them and scores a local model folder with `cardinal read`.

## 6. Rebuild

    uv run modal run --detach scripts/modal_pipeline.py --step build3b   # fonts + pages, ~6 min
    uv run modal run scripts/modal_pipeline.py --step synth3b             # ingest..decontaminate
    uv run modal run scripts/modal_pipeline.py --step heldout3b
    uv run modal run scripts/modal_pipeline.py --step merge3b
    uv run modal run scripts/modal_pipeline.py --step pack3b
    uv run modal run scripts/modal_pipeline.py --step collect3b


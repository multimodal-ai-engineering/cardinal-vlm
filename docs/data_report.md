# Data pipeline report

Full runs on Modal, Nov 25 2026, `scripts/modal_pipeline.py`. Every number below is read from
the stage `stats.json` files of the runs (on the Modal Volume `cardinal-data` under
`runs/full_stage1/`, `runs/full_stage2/` and `runs/full_stage2b/`; copies in local
`runs/modal/report/`) or from the step logs in `runs/modal/`.

- Stage 1: `configs/pipeline_full.yaml`. Ingest to dedup ran at commit `628b166-dirty`;
  decontaminate to pack were rerun on Nov 27 at `fb7914d-dirty` (Rule 4 rerun, below). Other
  sessions committed the tree during the runs. Score on one L4.
- Stage 2, photo-focused (102,136 rows, the Dec 8 fallback): `configs/pipeline_stage2.yaml`,
  ingest to dedup at `2fefee5-dirty`, decontaminate to pack rerun on Nov 27 at `fb7914d-dirty`.
  A first run with 50,000 Open Images rows gave 89,380 mixed rows; it was rerun with 80,000.
- Stage 2, broadened (517,746 rows): `configs/pipeline_stage2_broad.yaml`, maintainer decisions Nov 26
  and Nov 27, all stages rerun on Nov 27 at `fb7914d-dirty`.
- The removed.png grids are copied to `docs/data_report/`. They show training-pool images
  (COCO train with license ids 4, 5, 7, 8; Open Images CC BY 2.0; rendered charts, tables,
  pages and scenes). The decontaminate grids show training images that matched an eval image.

## Rule 4 rerun with TextVQA val and ChartQA test (Nov 27)

TextVQA val and ChartQA test were added to the eval manifests after stage 1 and the 102k stage 2
were built. Both were rerun from decontaminate onward (decontaminate, score, select, pack), so every
variant tag points at a new version. The versions before the rerun keep their data under
`<tag>_pre_textvqa` tags; their stats are in `runs/<run>/<stage>_pre_textvqa/`.
Decontaminate now removes 444 stage-1 rows (363 sha256, 65 pHash, 13 Flickr id, 3 caption n-gram) and 233 stage-2 rows (159 sha256, 65 pHash, 7 Flickr id, 2 caption n-gram).
A read-only check (`--step check_new_evals`) finds no row left in any of the three packed variants
that matches an eval image or eval text.

| Dataset | Variant | Rows before | Rows after | Packed rows after | Tokens after | Answer tokens after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| stage 1 | v_raw | 241,138 | 240,761 | 71,549 | 35,151,375 | 12,154,085 |
| stage 1 | v_dedup | 239,061 | 238,696 | 70,721 | 34,744,041 | 12,035,591 |
| stage 1 | v_dedup_filter | 196,710 | 196,404 | 58,849 | 28,883,141 | 9,715,997 |
| stage 1 | v_dedup_filter_mix | 178,633 | 178,283 | 46,144 | 22,626,677 | 8,087,817 |
| stage 2 (102k) | v_dedup_filter_mix | 102,147 | 102,136 | 27,868 | 13,766,700 | 2,926,872 |

## Pack fixes, Nov 25

- The newline that ends each answer turn is now scored (`loss_mask` 1), so the model learns
  where an answer stops. Prompt tokens, image placeholders and padding stay 0; the final
  `<eos>` stays 1. Every packed table was repacked: tokens and packed rows are unchanged, and
  answer tokens grow by one per answer turn.
  The table shows the Nov 25 repack (before the Rule 4 rerun above).
- Stage-2 rows without a caption (Cauldron QA) had been given a caption turn answered "None",
  and the four caption prompts had collapsed to one, after a concurrent edit to
  `pack.turns_for`. Both are fixed; the 102k stage 2 was repacked (it had 29,464 extra
  " None" answer tokens).

| Packed table | Tokens | Answer tokens, before | Answer tokens, after |
| --- | ---: | ---: | ---: |
| stage 1 v_raw | 35,187,692 | 11,770,769 | 12,167,666 |
| stage 1 v_dedup | 34,779,284 | 11,656,889 | 12,048,794 |
| stage 1 v_dedup_filter | 28,912,804 | 9,396,253 | 9,727,042 |
| stage 1 v_dedup_filter_mix | 22,670,247 | 7,850,155 | 8,101,343 |
| stage 2 (102k) v_dedup_filter_mix | 13,770,743 | 2,630,972 | 2,928,556 |

## Stage 1 similarity filter: global cut replaced by a per-source cut

Maintainer decision, Nov 25. The first stage-1 select used one cut, `siglip_cos >= 0.10`. It removed
46,570 rows, nearly all Open Images narratives. Select and pack were re-run from the same
`scored` version (v5) with `siglip_cos_drop_fraction: 0.10`: the lowest 10% of each source by
SigLIP image-text cosine. The earlier filtered versions keep their data under the tags
`v_dedup_filter_global_cos` (v8), `v_dedup_filter_mix_global_cos` (v9) and
`packed_v_dedup_filter_global_cos` / `packed_v_dedup_filter_mix_global_cos` (packed v3, v4);
their stats are in `runs/full_stage1/select_global_cos/` and `pack_global_cos/`. The four
variant tags point at the new versions. v_raw and v_dedup were rewritten with the same rows.
The row counts below are from Nov 25, before the Rule 4 rerun; current counts are in the Rule 4
table above and in the stage-1 section.

Rows are images. A COCO row's cosine is computed on its first COCO caption, so COCO captions and
COCO narratives share one score and are cut together, as the source `coco_train2017`.

| Variant | Rows, global cut | Rows, per-source cut | Packed rows, global | Packed rows, per-source | Caption samples, per-source |
| --- | ---: | ---: | ---: | ---: | ---: |
| v_raw | 241,138 | 241,138 | 71,623 | 71,623 | 396,897 |
| v_dedup | 239,061 | 239,061 | 70,793 | 70,793 | 391,905 |
| v_dedup_filter | 176,361 | 196,710 | 55,792 | 58,910 | 330,789 |
| v_dedup_filter_mix | 151,739 | 178,633 | 39,225 | 46,234 | 251,188 |

| Source | v_dedup_filter, global | v_dedup_filter, per-source | v_dedup_filter_mix, global | v_dedup_filter_mix, per-source |
| --- | ---: | ---: | ---: | ---: |
| coco_train2017 | 27,802 | 26,438 | 12,139 | 14,291 |
| textcaps | 19,581 | 18,434 | 10,622 | 12,504 |
| open_images | 128,978 | 151,838 | 128,978 | 151,838 |

## Modal path check: 2,000-row sample

`configs/pipeline.yaml` (2,000 COCO rows, 500 Track A scenes, injected rows) run on Modal and
on the laptop with the same code. Every stage gives the same counts and removals, and pack
gives the same packed rows and tokens per variant (v_raw 435 rows, 214,866 tokens).

| Stage | Local rows in -> out | Modal rows in -> out | Removed by reason identical |
| --- | --- | --- | --- |
| ingest | 2,520 -> 2,520 | 2,520 -> 2,520 | yes |
| validate | 2,520 -> 2,511 | 2,520 -> 2,511 | yes |
| dedup | 2,511 -> 2,500 | 2,511 -> 2,500 | yes |
| decontaminate | 2,500 -> 2,478 | 2,500 -> 2,478 | yes |
| score | 2,478 -> 2,470 | 2,478 -> 2,470 | yes |
| select | 2,470 -> 1,924 | 2,470 -> 1,924 | yes |
| pack | 1,924 -> 354 | 1,924 -> 354 | yes |
| load | 354 -> 354 | 354 -> 354 | yes |

# Stage 1: captions (`configs/pipeline_full.yaml`)

Generated by `pipeline.report` from `runs/full_stage1/*/stats.json`. Commit `628b166458f866c89ea44ee223b9406e04f165b2-dirty`, seed 0.
The removed.png grids are copied to `docs/data_report/pipeline_full`.

### Rows per stage

| Stage | Input | Output | Rows in | Rows out | Removed | Grid |
| --- | --- | --- | ---: | ---: | ---: | --- |
| ingest | - | raw (v1) | 241,789 | 241,789 | 0 | [removed.png](data_report/pipeline_full/ingest_removed.png) |
| validate | raw (v1) | validated (v2) | 241,789 | 241,208 | 581 | [removed.png](data_report/pipeline_full/validate_removed.png) |
| dedup | validated (v2) | deduped (v3) | 241,208 | 240,827 | 381 | [removed.png](data_report/pipeline_full/dedup_removed.png) |
| decontaminate | deduped (v3) | decontaminated (v14) | 240,827 | 240,383 | 444 | [removed.png](data_report/pipeline_full/decontaminate_removed.png) |
| score | decontaminated (v14) | scored (v15) | 240,383 | 238,696 | 1,687 | [removed.png](data_report/pipeline_full/score_removed.png) |
| select | scored (v15) | v_dedup_filter_mix (v19) | 238,696 | 178,283 | 60,413 | [removed.png](data_report/pipeline_full/select_removed.png) |
| pack | v_dedup_filter_mix (v19) | packed_v_dedup_filter_mix (v16) | 178,283 | 46,144 | 0 | [removed.png](data_report/pipeline_full/pack_removed.png) |
| load | not run | | | | | |

### Removed by reason

| Stage | Reason | Rows |
| --- | --- | ---: |
| validate | bad_aspect | 399 |
| validate | caption_length | 41 |
| validate | not_english | 141 |
| dedup | exact_sha256 | 2 |
| dedup | near_phash | 379 |
| decontaminate | eval_caption_ngram | 3 |
| decontaminate | eval_flickr_id | 13 |
| decontaminate | eval_phash | 65 |
| decontaminate | eval_sha256 | 363 |
| score | semantic_siglip | 1,687 |
| select | filter_max_brightness | 235 |
| select | filter_max_clipped_fraction | 4,381 |
| select | filter_min_brightness | 1,100 |
| select | filter_min_caption_tokens | 723 |
| select | filter_min_caption_ttr | 8,808 |
| select | filter_min_sharpness | 2,221 |
| select | filter_min_side | 956 |
| select | filter_siglip_cos_low_pct | 23,868 |
| select | mix_downsample | 18,121 |

### Decontamination

- Rows dropped for an eval image (sha256 or pHash): 441.
- Rows dropped because every caption matched eval text: 3.
- Captions dropped from kept rows (13-gram overlap, or exact match for eval captions under 13 words): 2083 on 1893 rows.
- COCO train/val image id overlap: 0.
- QA turns dropped (13-gram overlap of the question with eval text): 0 on 0 kept rows. Rows dropped with no turn left: 0.

| Reason / eval set | Rows |
| --- | ---: |
| eval_caption_ngram/text | 3 |
| eval_flickr_id/coco_val2017 | 10 |
| eval_flickr_id/textvqa_val | 3 |
| eval_phash/chartqa_test | 1 |
| eval_phash/coco_val2017 | 1 |
| eval_phash/mmbench_dev | 55 |
| eval_phash/textvqa_val | 8 |
| eval_sha256/textvqa_val | 363 |

### Variants

| Variant | Rows | By source | Packed rows | Tokens | Answer tokens | Fill |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| v_raw | 240,761 | coco_train2017 30,711, open_images 188,246, textcaps 21,804 | 71549 | 35151375 | 12154085 | 0.9596 |
| v_dedup | 238,696 | coco_train2017 30,123, open_images 187,008, textcaps 21,565 | 70721 | 34744041 | 12035591 | 0.9595 |
| v_dedup_filter | 196,404 | coco_train2017 26,435, open_images 151,540, textcaps 18,429 | 58849 | 28883141 | 9715997 | 0.9586 |
| v_dedup_filter_mix | 178,283 | coco_train2017 14,263, open_images 151,540, textcaps 12,480 | 46144 | 22626677 | 8087817 | 0.9577 |

### Select by source

Removals by reason and source (share of the source's scored rows in brackets).

| Reason | coco_train2017 | open_images | textcaps |
| --- | ---: | ---: | ---: |
| filter_max_brightness | 10 (0.0%) | 192 (0.1%) | 33 (0.2%) |
| filter_max_clipped_fraction | 214 (0.7%) | 3,555 (1.9%) | 612 (2.8%) |
| filter_min_brightness | 20 (0.1%) | 1,044 (0.6%) | 36 (0.2%) |
| filter_min_caption_tokens | 185 (0.6%) | 517 (0.3%) | 21 (0.1%) |
| filter_min_caption_ttr | 1 (0.0%) | 8,807 (4.7%) | 0 (0.0%) |
| filter_min_sharpness | 113 (0.4%) | 1,991 (1.1%) | 117 (0.5%) |
| filter_min_side | 133 (0.4%) | 662 (0.4%) | 161 (0.7%) |
| filter_siglip_cos_low_pct | 3,012 (10.0%) | 18,700 (10.0%) | 2,156 (10.0%) |
| mix_downsample | 12,172 (40.4%) | 0 (0.0%) | 5,949 (27.6%) |
| scored rows | 30,123 | 187,008 | 21,565 |

Per-source similarity cut (lowest 10% of each source):

| Source | Scored rows | Dropped | Highest dropped cos | Lowest kept cos | Grid |
| --- | ---: | ---: | ---: | ---: | --- |
| coco_train2017 | 30,123 | 3,012 | 0.1109 | 0.1109 | [grid](data_report/pipeline_full/select_removed_siglip_coco_train2017.png) |
| open_images | 187,008 | 18,700 | 0.0794 | 0.0794 | [grid](data_report/pipeline_full/select_removed_siglip_open_images.png) |
| textcaps | 21,565 | 2,156 | 0.1196 | 0.1196 | [grid](data_report/pipeline_full/select_removed_siglip_textcaps.png) |

### Storage

Ingest wrote 241,787 distinct images to the images table for 241,789 rows. Rows whose download failed: 0 ({}). Stage versions hold the sha256 key only.

| Dataset | URI | MB on disk |
| --- | --- | ---: |
| images | `data/lance/full/images.lance` | 13,423.6 |
| stage tables | `data/lance/full/stage1.lance` | 7,486.3 |
| packed | `data/lance/full/packed.lance` | 1,695.0 |
| eval manifest | `data/lance/full/eval_manifest.lance` | 3.4 |
| total | | 22,608.4 |

# Stage 2, photo-focused, 102k rows (`configs/pipeline_stage2.yaml`)

Generated by `pipeline.report` from `runs/full_stage2/*/stats.json`. Commit `2fefee5b9a00a0a3e21036c80ef614f49176a2c3-dirty`, seed 0.
The removed.png grids are copied to `docs/data_report/pipeline_stage2`.

### Rows per stage

| Stage | Input | Output | Rows in | Rows out | Removed | Grid |
| --- | --- | --- | ---: | ---: | ---: | --- |
| ingest | - | raw (v10) | 176,264 | 176,264 | 0 | [removed.png](data_report/pipeline_stage2/ingest_removed.png) |
| validate | raw (v10) | validated (v11) | 176,264 | 166,972 | 9,292 | [removed.png](data_report/pipeline_stage2/validate_removed.png) |
| dedup | validated (v11) | deduped (v12) | 166,972 | 166,743 | 229 | [removed.png](data_report/pipeline_stage2/dedup_removed.png) |
| decontaminate | deduped (v12) | decontaminated (v19) | 166,743 | 166,510 | 233 | [removed.png](data_report/pipeline_stage2/decontaminate_removed.png) |
| score | decontaminated (v19) | scored (v20) | 166,510 | 165,751 | 759 | [removed.png](data_report/pipeline_stage2/score_removed.png) |
| select | scored (v20) | v_dedup_filter_mix (v24) | 165,751 | 102,136 | 63,615 | [removed.png](data_report/pipeline_stage2/select_removed.png) |
| pack | v_dedup_filter_mix (v24) | packed_v_dedup_filter_mix (v5) | 102,136 | 27,868 | 2,064 | [removed.png](data_report/pipeline_stage2/pack_removed.png) |
| load | not run | | | | | |

### Removed by reason

| Stage | Reason | Rows |
| --- | --- | ---: |
| validate | bad_aspect | 9,240 |
| validate | caption_length | 20 |
| validate | not_english | 32 |
| dedup | exact_sha256 | 16 |
| dedup | near_phash | 213 |
| decontaminate | eval_caption_ngram | 2 |
| decontaminate | eval_flickr_id | 7 |
| decontaminate | eval_phash | 65 |
| decontaminate | eval_sha256 | 159 |
| score | semantic_siglip | 759 |
| select | filter_max_brightness | 128 |
| select | filter_max_clipped_fraction | 2,204 |
| select | filter_min_brightness | 485 |
| select | filter_min_caption_tokens | 379 |
| select | filter_min_caption_ttr | 3,070 |
| select | filter_min_sharpness | 1,036 |
| select | filter_min_side | 569 |
| select | filter_min_siglip_cos | 20,224 |
| select | mix_downsample | 35,520 |
| pack | too_long | 2,064 |

### Decontamination

- Rows dropped for an eval image (sha256 or pHash): 231.
- Rows dropped because every caption matched eval text: 2.
- Captions dropped from kept rows (13-gram overlap, or exact match for eval captions under 13 words): 2082 on 1893 rows.
- COCO train/val image id overlap: 0.
- QA turns dropped (13-gram overlap of the question with eval text): 6 on 6 kept rows. Rows dropped with no turn left: 0.

| Reason / eval set | Rows |
| --- | ---: |
| eval_caption_ngram/text | 2 |
| eval_flickr_id/coco_val2017 | 4 |
| eval_flickr_id/textvqa_val | 3 |
| eval_phash/coco_val2017 | 3 |
| eval_phash/mmbench_dev | 54 |
| eval_phash/textvqa_val | 8 |
| eval_sha256/textvqa_val | 159 |

### Variants

| Variant | Rows | By source | Packed rows | Tokens | Answer tokens | Fill |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| v_raw | 166,738 | cauldron_clevr 12,000, cauldron_finqa 1,022, cauldron_plotqa 12,000, cauldron_robut_wtq 8,374, cauldron_tat_qa 1,067, cauldron_textvqa 21,898, coco_train2017 30,711, open_images 79,666 | - | - | - | - |
| v_dedup | 165,751 | cauldron_clevr 12,000, cauldron_finqa 1,022, cauldron_plotqa 11,999, cauldron_robut_wtq 8,361, cauldron_tat_qa 1,067, cauldron_textvqa 21,816, coco_train2017 30,123, open_images 79,363 | - | - | - | - |
| v_dedup_filter | 137,656 | cauldron_clevr 12,000, cauldron_finqa 1,022, cauldron_plotqa 11,999, cauldron_robut_wtq 8,361, cauldron_tat_qa 1,067, cauldron_textvqa 20,749, coco_train2017 27,799, open_images 54,659 | - | - | - | - |
| v_dedup_filter_mix | 102,136 | cauldron_clevr 7,207, cauldron_finqa 618, cauldron_plotqa 7,207, cauldron_robut_wtq 7,207, cauldron_tat_qa 618, cauldron_textvqa 12,355, coco_train2017 27,799, open_images 39,125 | 27868 | 13766700 | 2926872 | 0.9648 |

### Select by source

Removals by reason and source (share of the source's scored rows in brackets).

| Reason | cauldron_clevr | cauldron_finqa | cauldron_plotqa | cauldron_robut_wtq | cauldron_tat_qa | cauldron_textvqa | coco_train2017 | open_images |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| filter_max_brightness | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 40 (0.2%) | 12 (0.0%) | 76 (0.1%) |
| filter_max_clipped_fraction | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 674 (3.1%) | 223 (0.7%) | 1,307 (1.6%) |
| filter_min_brightness | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 44 (0.2%) | 21 (0.1%) | 420 (0.5%) |
| filter_min_caption_tokens | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 196 (0.7%) | 183 (0.2%) |
| filter_min_caption_ttr | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (0.0%) | 3,069 (3.9%) |
| filter_min_sharpness | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 124 (0.6%) | 119 (0.4%) | 793 (1.0%) |
| filter_min_side | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 185 (0.8%) | 140 (0.5%) | 244 (0.3%) |
| filter_min_siglip_cos | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1,612 (5.4%) | 18,612 (23.5%) |
| mix_downsample | 4,793 (39.9%) | 404 (39.5%) | 4,792 (39.9%) | 1,154 (13.8%) | 449 (42.1%) | 8,394 (38.5%) | 0 (0.0%) | 15,534 (19.6%) |
| scored rows | 12,000 | 1,022 | 11,999 | 8,361 | 1,067 | 21,816 | 30,123 | 79,363 |

### Storage

Ingest wrote 176,239 distinct images to the images table for 176,264 rows. Rows whose download failed: 0 ({}). Stage versions hold the sha256 key only.

| Dataset | URI | MB on disk |
| --- | --- | ---: |
| images | `data/lance/stage2/images.lance` | 8,340.4 |
| stage tables | `data/lance/stage2/stage2.lance` | 4,626.4 |
| packed | `data/lance/stage2/packed.lance` | 154.0 |
| eval manifest | `data/lance/stage2/eval_manifest.lance` | 4.9 |
| total | | 13,125.7 |

# Stage 2, broadened (`configs/pipeline_stage2_broad.yaml`)

Generated by `pipeline.report` from `runs/full_stage2b/*/stats.json`. Commit `fb7914da2b06e0799fb1c63851c1b7349f6d9dad-dirty`, seed 0.
The removed.png grids are copied to `docs/data_report/pipeline_stage2_broad`.

### Rows per stage

| Stage | Input | Output | Rows in | Rows out | Removed | Grid |
| --- | --- | --- | ---: | ---: | ---: | --- |
| ingest | - | raw (v14) | 681,255 | 681,255 | 0 | [removed.png](data_report/pipeline_stage2_broad/ingest_removed.png) |
| validate | raw (v14) | validated (v15) | 681,255 | 652,263 | 28,992 | [removed.png](data_report/pipeline_stage2_broad/validate_removed.png) |
| dedup | validated (v15) | deduped (v16) | 652,263 | 651,394 | 869 | [removed.png](data_report/pipeline_stage2_broad/dedup_removed.png) |
| decontaminate | deduped (v16) | decontaminated (v17) | 651,394 | 650,897 | 497 | [removed.png](data_report/pipeline_stage2_broad/decontaminate_removed.png) |
| score | decontaminated (v17) | scored (v18) | 650,897 | 649,207 | 1,690 | [removed.png](data_report/pipeline_stage2_broad/score_removed.png) |
| select | scored (v18) | v_dedup_filter_mix (v26) | 649,207 | 517,746 | 131,461 | [removed.png](data_report/pipeline_stage2_broad/select_removed.png) |
| pack | v_dedup_filter_mix (v26) | packed_v_dedup_filter_mix (v3) | 517,746 | 218,641 | 1 | [removed.png](data_report/pipeline_stage2_broad/pack_removed.png) |
| load | not run | | | | | |

### Removed by reason

| Stage | Reason | Rows |
| --- | --- | ---: |
| validate | bad_aspect | 28,798 |
| validate | caption_length | 41 |
| validate | not_english | 141 |
| validate | too_small | 12 |
| dedup | exact_sha256 | 490 |
| dedup | near_phash | 379 |
| decontaminate | eval_caption_ngram | 3 |
| decontaminate | eval_flickr_id | 13 |
| decontaminate | eval_phash | 118 |
| decontaminate | eval_sha256 | 363 |
| score | semantic_siglip | 1,690 |
| select | filter_max_brightness | 250 |
| select | filter_max_clipped_fraction | 4,595 |
| select | filter_min_brightness | 1,126 |
| select | filter_min_caption_tokens | 724 |
| select | filter_min_caption_ttr | 8,808 |
| select | filter_min_sharpness | 2,305 |
| select | filter_min_side | 1,031 |
| select | filter_siglip_cos_low_pct | 8,407 |
| select | mix_downsample | 104,215 |
| pack | too_long | 1 |

### Decontamination

- Rows dropped for an eval image (sha256 or pHash): 494.
- Rows dropped because every caption matched eval text: 3.
- Captions dropped from kept rows (13-gram overlap, or exact match for eval captions under 13 words): 2083 on 1893 rows.
- COCO train/val image id overlap: 0.
- QA turns dropped (13-gram overlap of the question with eval text): 36 on 36 kept rows. Rows dropped with no turn left: 0.

| Reason / eval set | Rows |
| --- | ---: |
| eval_caption_ngram/text | 3 |
| eval_flickr_id/coco_val2017 | 10 |
| eval_flickr_id/textvqa_val | 3 |
| eval_phash/chartqa_test | 38 |
| eval_phash/coco_val2017 | 5 |
| eval_phash/mmbench_dev | 63 |
| eval_phash/textvqa_val | 12 |
| eval_sha256/textvqa_val | 363 |

### Variants

| Variant | Rows | By source | Packed rows | Tokens | Answer tokens | Fill |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| v_raw | 651,762 | cauldron_clevr 50,000, cauldron_plotqa 69,970, coco_train2017 30,711, doclaynet 75,848, fv_clevr_math 8,426, fv_mapqa 36,981, open_images 188,246, pubtabnet 28,601, synthchartnet 138,830, synthcodenet 2,345, textvqa 21,804 | - | - | - | - |
| v_dedup | 649,207 | cauldron_clevr 50,000, cauldron_plotqa 69,947, coco_train2017 30,123, doclaynet 75,406, fv_clevr_math 8,426, fv_mapqa 36,971, open_images 187,065, pubtabnet 28,596, synthchartnet 138,824, synthcodenet 2,345, textvqa 21,504 | - | - | - | - |
| v_dedup_filter | 621,961 | cauldron_clevr 50,000, cauldron_plotqa 69,947, coco_train2017 29,399, doclaynet 75,406, fv_clevr_math 8,426, fv_mapqa 36,971, open_images 161,947, pubtabnet 28,596, synthchartnet 138,824, synthcodenet 2,345, textvqa 20,100 | - | - | - | - |
| v_dedup_filter_mix | 517,746 | cauldron_clevr 35,000, cauldron_plotqa 60,000, coco_train2017 29,399, doclaynet 30,000, fv_clevr_math 8,000, fv_mapqa 36,000, open_images 161,947, pubtabnet 25,000, synthchartnet 110,000, synthcodenet 2,300, textvqa 20,100 | 218641 | 108901681 | 22325822 | 0.9728 |

### Select by source

Removals by reason and source (share of the source's scored rows in brackets).

| Reason | cauldron_clevr | cauldron_plotqa | coco_train2017 | doclaynet | fv_clevr_math | fv_mapqa | open_images | pubtabnet | synthchartnet | synthcodenet | textvqa |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| filter_max_brightness | 0 (0.0%) | 0 (0.0%) | 12 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 201 (0.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 37 (0.2%) |
| filter_max_clipped_fraction | 0 (0.0%) | 0 (0.0%) | 229 (0.8%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 3,718 (2.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 648 (3.0%) |
| filter_min_brightness | 0 (0.0%) | 0 (0.0%) | 24 (0.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1,062 (0.6%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 40 (0.2%) |
| filter_min_caption_tokens | 0 (0.0%) | 0 (0.0%) | 185 (0.6%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 518 (0.3%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 21 (0.1%) |
| filter_min_caption_ttr | 0 (0.0%) | 0 (0.0%) | 1 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 8,807 (4.7%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| filter_min_sharpness | 0 (0.0%) | 0 (0.0%) | 127 (0.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 2,056 (1.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 122 (0.6%) |
| filter_min_side | 0 (0.0%) | 0 (0.0%) | 146 (0.5%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 707 (0.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 178 (0.8%) |
| filter_siglip_cos_low_pct | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 8,049 (4.3%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 358 (1.7%) |
| mix_downsample | 15,000 (30.0%) | 9,947 (14.2%) | 0 (0.0%) | 45,406 (60.2%) | 426 (5.1%) | 971 (2.6%) | 0 (0.0%) | 3,596 (12.6%) | 28,824 (20.8%) | 45 (1.9%) | 0 (0.0%) |
| scored rows | 50,000 | 69,947 | 30,123 | 75,406 | 8,426 | 36,971 | 187,065 | 28,596 | 138,824 | 2,345 | 21,504 |

Per-source similarity cut (lowest 10% of each source):

| Source | Scored rows | Dropped | Highest dropped cos | Lowest kept cos | Grid |
| --- | ---: | ---: | ---: | ---: | --- |
| coco_train2017 | 30,123 | 3,012 | 0.1109 | 0.1109 | [grid](data_report/pipeline_stage2_broad/select_removed_siglip_coco_train2017.png) |
| open_images | 187,065 | 18,706 | 0.0794 | 0.0794 | [grid](data_report/pipeline_stage2_broad/select_removed_siglip_open_images.png) |
| textvqa | 21,504 | 2,150 | 0.1196 | 0.1196 | [grid](data_report/pipeline_stage2_broad/select_removed_siglip_textvqa.png) |

Caption-only cut: 15,461 rows below the cut kept their other turns without the caption; 8,407 caption-only rows were dropped.

### Storage

Ingest wrote 680,759 distinct images to the images table for 681,255 rows. Rows whose download failed: 0 ({}). Stage versions hold the sha256 key only.

| Dataset | URI | MB on disk |
| --- | --- | ---: |
| images | `data/lance/stage2b/images.lance` | 25,637.6 |
| stage tables | `data/lance/stage2b/stage2b.lance` | 10,267.3 |
| packed | `data/lance/stage2b/packed.lance` | 601.0 |
| eval manifest | `data/lance/stage2b/eval_manifest.lance` | 7.6 |
| total | | 36,513.5 |

# Broadened stage 2: sources, legibility rule and mix

Maintainer decisions Nov 26 (`docs/research/stage2_sources.md`). FinTabNet and AI2D
are not used: neither license could be confirmed from a primary source (`LICENSES.md`).

## Legibility rule at 224 px (`configs/pipeline_stage2_broad.yaml`, `pipeline/legibility.py`)

Kept: page type, layout and region, chart type, largest and smallest category, counts of marks,
yes/no comparisons, scene objects, and text whose estimated height after the resize to 224 x 224 is
at least 8 px (TextOCR word boxes for TextVQA answers; line count and line length for code).
Deferred turns and rows are stored under `data/catalog/stage2b/deferred/` for v0.2 (tiling).
Turn counts are after the 8-turn cap for kept turns, and before it for deferred turns.

| Source | Rule | Rows read | Rows kept | Rows deferred | Turns kept | Turns deferred |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cauldron_plotqa | by_answer_type | 70,000 | 69,976 | 24 | 471,677 | 8,488,852 |
| cauldron_clevr | keep_all | 50,000 | 50,000 | 0 | 399,994 | 0 |
| cauldron_robut_wtq | defer_all | 38,246 | 0 | 38,246 | 0 | 44,096 |
| cauldron_tat_qa | defer_all | 2,199 | 0 | 2,199 | 0 | 13,215 |
| cauldron_finqa | defer_all | 5,276 | 0 | 5,276 | 0 | 6,251 |
| fv_mapqa | by_answer_type | 37,417 | 36,981 | 436 | 149,903 | 333,090 |
| fv_clevr_math | keep_all | 29,476 | 29,476 | 0 | 210,196 | 0 |
| synthchartnet | synthchartnet | 138,890 | 138,890 | 0 | 511,242 | 138,890 |
| synthcodenet | synthcodenet | 24,198 | 3,015 | 21,183 | 3,015 | 21,183 |
| doclaynet | doclaynet | 75,864 | 75,864 | 0 | 245,536 | 0 |
| pubtabnet | pubtabnet | 78,250 | 56,314 | 21,936 | 112,628 | 43,872 |
| textvqa (TextVQA + TextOCR) | text height | 21,953 | 21,953 | 0 | 33,350 | 20,793 |

Every TextVQA row is kept because each has a TextCaps caption; 38% of its questions are deferred.

## Photo rows: lnqa, VisDial, VQAv2

- lnqa: 302,780 rows scanned; 118,294 matched an image we hold under the stage-1 license rules (113,228 Open Images, 339 COCO; the rest are TextCaps images, not used). Unmatched rows (unknown license, including Flickr30k and ADE20k) are dropped. lnqa turns: 569,567.
- VisDial: every one of the 30,836 license-filtered COCO images has a dialog (308,360 turns). VQAv2 turns: 98,285.
- Each turn carries its group; pack splits each group into conversations of 2-5 turns (sizes as even as possible), with the caption turn first.

## Mix (`v_dedup_filter_mix`)

Nov 25: similarity cut on whole rows, CLEVR-Math rows dropped as duplicates of CLEVR images.
Nov 27 (maintainer decisions): the similarity cut removes only captions (a row with other turns keeps them;
15,461 rows kept their turns without the caption, 8,407 caption-only rows were dropped),
and CLEVR-Math turns are merged into the CLEVR row with the same image (21,050 rows merged, 8,426
unmatched CLEVR-Math rows kept as rows). Mixture weights are target rows set from a first select pass
(each at most what v_dedup_filter holds): all natural-photo rows are kept, the other targets are unchanged
from Nov 25 (`configs/pipeline_stage2_broad.yaml` comment).

| Category | Source | Rows, Nov 25 | Rows, Nov 27 | Share, Nov 27 |
| --- | --- | ---: | ---: | ---: |
| Natural photos | coco_train2017 | 26,435 | 29,399 | 5.7% |
| Natural photos | open_images | 151,585 | 161,947 | 31.3% |
| Natural photos | textvqa | 18,377 | 20,100 | 3.9% |
| **Natural photos** | | **196,397** | **211,446** | **40.8%** |
| Charts | cauldron_plotqa | 60,000 | 60,000 | 11.6% |
| Charts | synthchartnet | 110,000 | 110,000 | 21.2% |
| Charts | fv_mapqa | 36,000 | 36,000 | 7.0% |
| **Charts** | | **206,000** | **206,000** | **39.8%** |
| Documents and tables | doclaynet | 30,000 | 30,000 | 5.8% |
| Documents and tables | pubtabnet | 25,000 | 25,000 | 4.8% |
| **Documents and tables** | | **55,000** | **55,000** | **10.6%** |
| Rendered scenes | cauldron_clevr | 35,000 | 35,000 | 6.8% |
| Rendered scenes | fv_clevr_math | 8,000 | 8,000 | 1.5% |
| **Rendered scenes** | | **43,000** | **43,000** | **8.3%** |
| Code | synthcodenet | 2,300 | 2,300 | 0.4% |
| **Code** | | **2,300** | **2,300** | **0.4%** |
| **Total** | | **502,697** | **517,746** | |

Pack, Nov 25: 689,241 conversations, 203,921 packed rows, 101,518,392 tokens, 20,992,294 answer tokens.
Pack, Nov 27: 743,688 conversations (1 longer than 512 tokens), 218,641 packed rows, 108,901,681 tokens, 22,325,822 answer tokens, fill 97.3%.

## Notes

- CLEVR-Math images are CLEVR images: 21,050 of 29,476 CLEVR-Math rows share an image with a sampled CLEVR row; their turns are now merged into it (own group, own conversations).
- PubTabNet: 27,704 tables fail the 3:1 aspect limit in validate, on top of 21,936 deferred by the row rule.
- SynthChartNet labels come from the source tables and sometimes name a header ("In millions of dollars") that the chart draws as a category; answers match the image.
- Decontamination: the 37 ChartQA pHash matches come from SynthChartNet (23), DocLayNet (8) and PlotQA (6), and look like false positives on plain white charts; SynthCodeNet also matched 3 COCO val photos by pHash (false positives). They are dropped anyway (conservative).
- Similarity cut: lowest 10% per source by image-caption cosine, applied to captions only (maintainer decision Nov 27).

# RESULTS.md

Results for Cardinal's Track B model. Every number below the pre-registration is generated from `runs/*.jsonl` by `make results`.

## Pre-registration

Date: 2026-11-25. Written before any Track B training run. This section is frozen at git tag `prereg-v0.2` and is never edited. Changes to the plan go in "Changes from pre-registration" below.

### Question

At a fixed compute budget, which data-curation steps change a tiny vision-language model's quality, and by how much?

### Hypothesis

We expect the quality filter (`v_dedup` to `v_dedup_filter`) to matter most, mainly through the image-text similarity threshold. Stage 1 trains only the connector, which learns to map image features into the language model's input space. A caption that does not describe its image gives the connector a wrong target, and the connector has few parameters to absorb that noise.

We expect deduplication (`v_raw` to `v_dedup`) to matter least. The sources are curated and license-filtered, so we expect few exact or near duplicates.

We expect the mixture step (`v_dedup_filter` to `v_dedup_filter_mix`) to change CV-Bench more than CIDEr. It changes how much the model sees of spatial descriptions relative to short object captions.

We also expect every difference to be small, because stage 2 is identical across variants and may wash out stage-1 differences. A result where no difference exceeds the seed spread is a plausible outcome. It will be reported as such.

### Design

- **Model:** fixed for all runs. SigLIP 2 base patch16-224 vision encoder (frozen), pixel shuffle by 2 (196 to 49 image tokens), 2-layer MLP connector, SmolLM2-360M language model.
- **Variants (stage-1 data only):** every variant is license-filtered, validated and decontaminated against all eval sets.
  - `v_raw`: no deduplication, no quality filter, natural source mix.
  - `v_dedup`: `v_raw` with exact (sha256), perceptual (pHash) and semantic (SigLIP embedding) image deduplication. Deduplication works on images; all captions of a kept image are kept.
  - `v_dedup_filter`: `v_dedup` with the score thresholds in the pipeline config (image-text similarity, caption informativeness, image quality).
  - `v_dedup_filter_mix`: `v_dedup_filter` with the source mixture weights in the pipeline config.
- **Held fixed:** model, optimizer, learning-rate schedule, batch size, sequence length, step count and token count. The stage-1 token budget equals one epoch of `v_dedup_filter_mix`. Smaller variants repeat data to reach it; larger variants are subsampled to it.
- **Stage 2:** identical data, steps and hyperparameters for every run, starting from that run's stage-1 checkpoint. The language model and connector are trained; the vision encoder stays frozen.
- **Seeds:** 3 per variant (0, 1, 2), 12 runs total. If the budget forces 2 seeds (0, 1), that change is recorded below before any sweep run starts. The seed sets connector initialization and data order.
- **Pipeline config and Lance version tags** for each variant are recorded in each run's log.

### Metrics

- **Primary: CV-Bench** accuracy on all 2,638 questions, reported as the mean of 2D and 3D accuracy, as defined by the benchmark authors.
- **Secondary: COCO Captions CIDEr** on the 1,000 val2017 images with the lowest image ids. Greedy decoding, 30 new tokens at most, one fixed prompt.
- **Reference only: MMBench dev (English)** with CircularEval scoring. It is reported for comparison with other small VLMs and is not used to rank variants.
- **Exploratory: VQAv2** val subset accuracy. It is logged by the eval suite and is not used to rank variants.

### Decision rule

For two variants A and B on a metric, a difference counts only if |mean(A) - mean(B)| is larger than the range (max minus min across seeds) of both A and B. Any other difference is reported as "within seed spread". No other statistical claims are made.

### Logging

Every run logs its config, git commit, seed, data-variant tag, metrics, wall-clock time and cost to `runs/*.jsonl`. All tables and charts are generated from those logs by `make results`.

## Changes from pre-registration

- **2026-11-26, before any Track B training run.** Track B's scope broadened to a general-purpose small VLM (project decision). Stage 2 data grows to ~500k rows covering documents, charts, diagrams, text in images and multi-turn conversation. Stage 2 remains identical across all sweep runs, so the design is unchanged. Two exploratory metrics are added: TextVQA val accuracy and one document or chart QA set (named here once chosen). Like VQAv2, they are logged and not used to rank variants. The primary metric (CV-Bench), secondary metric (COCO CIDEr), reference metric (MMBench dev, CircularEval) and decision rule are unchanged.
- **2026-12-03, v0.3 high resolution (before any v0.3 run).** The v0.2 ablation (stage 1 data variants on the 224 px model) is unchanged and stays the pre-registered result. v0.3 is a new model line, built on top of it: SigLIP2 base patch16-512 in place of patch16-224 (`model/pins.py`), a 4 x 4 pixel shuffle (64 tokens per view instead of 49), tiles of 512 px with a budget of 9 tiles in any shape (`model/tiling.py:choose_grid_budget`), 2048-token rows for stages 3 and 3b, and the top 4 encoder blocks trained at 0.1x the lr in stages 3 and 3b (`configs/track_b_v03_*.yaml`). Stage 3 data changes at the same time: documents stored at up to 9 x 512 x 512 pixels, the aspect-ratio cap lifted from 3 to 9, DocLayNet reading turns at a 1024 px legibility side, ~30k synthetic charts and tables with exact values, and rotated copies of every multiple-choice row (`configs/pipeline_v03_*.yaml`). Two new exploratory evals: `synth_charts` (300 held-out charts, exact and relaxed match) and `synth_pages_hires` (the 300 held-out pages drawn at 1536 px). The data changes are not ablated against the resolution change: the goal for v0.3 (2026-12-03) is the best model within a fixed GPU budget, so the combined change trains first; the ablation needs one more stage-3 run per arm and seed (estimate in `configs/track_b_v03_stage3.yaml`). A data ablation on the v0.3 architecture (stage 3 with and without the data changes, same seeds) is deferred; if it runs, it gets its own dated pre-registration before its first run. v0.3 numbers are reported next to v0.2 numbers as a model comparison, not as a test of either change alone.

- **2026-12-07, v0.3.1 encoder A/B (before either arm runs).** v0.3 stage 3b reads words but not exact digit strings: on the held-out pages, amounts and ids are the weakest kinds, with the right format and wrong digits. Hypothesis: the frozen lower encoder blocks lose the detail that separates digits. Test: continue the v0.3 stage-3b checkpoint (track_b_v03_stage3b-20261204-175635-s0) for 1,500 steps on the same data, seed 0, in two arms that differ only in `vision_top_layers`: 4 (control, `configs/track_b_v031_ab_top4.yaml`) and 12 (`configs/track_b_v031_ab_all12.yaml`, encoder recomputed in backward). Metrics: synth_pages and synth_pages_hires exact match (primary), TextVQA (guard). Decision rule: train the next stage 3b with all 12 blocks if the all-12 arm beats control by at least 3 points on synth_pages_hires (about two standard errors at 900 questions) and loses no more than 2 points on TextVQA; otherwise keep 4. One seed, so a smaller gap is reported as no difference.

- **2026-12-07, v0.3.1 encoder A/B outcome.** The all-12 arm met both conditions of the rule above (columns "v0.3.1 A/B top 4" and "v0.3.1 A/B all 12" in Results). The next stage 3b (`configs/track_b_v031_stage3b.yaml`) trains all 12 blocks. It also changes the data: 180k synthetic pages (3x v0.3) and 80k replay rows (2x), from the v0.3 stage-3 checkpoint. Encoder and data change together, so v0.3.1 against v0.3 is a model comparison, not a test of either change. One seed: the A/B gap supports the choice, not an effect size. The asterisks on both arms mean only a local cost log had uncommitted changes.

- **2026-12-08, v0.3.2 photo text and charts (before any v0.3.2 run).** v0.3.1 trails SmolVLM-256M most on TextVQA and ChartQA. On TextVQA, most wrong answers are words unrelated to the reference, not misreadings. The likely cause: stage 2 kept a TextVQA question only if its answer text was legible at 224 px, and stored photos at 512 px, so the model never trained on small text in photos. On ChartQA, lookup questions are weak as well as computed ones, and the training charts come from one narrow set of styles. v0.3.2 continues the v0.3.1 stage-3b checkpoint (track_b_v031_stage3b-20261207-204435-s0) with the same model (all 12 encoder blocks learning) on: TextVQA, TextOCR and TextCaps train photos re-read at up to 9 x 512 px tiles, with the legibility rule applied at tile scale; synthetic charts in more layouts with lookup and computed questions; and replay of the v0.3.1 stage-3b mix. No new data source. Metrics: TextVQA and ChartQA relaxed (primary), scanned pages 1536 px exact match (guard), and the full eval table. Decision rule: v0.3.2 replaces v0.3.1 as the released model if it gains at least 3 points on TextVQA and at least 2 points on ChartQA, and loses no more than 2 points on scanned pages 1536 px; otherwise v0.3.1 is released. One seed.

- **2026-12-08, v0.3.2 note on the held-out charts (before any v0.3.2 run).** The v0.3.2 charts include grouped bars, a kind the held-out `synth_charts` set counts as unseen. For v0.3.2, its unseen split no longer measures a chart kind never trained on (lollipop charts still are). The set itself is unchanged.

- **2026-12-09, v0.3.2 outcome.** v0.3.2 (track_b_v032_stage3c-20261208-153003-s0) met all three conditions of the 2026-12-08 rule (columns "v0.3.1 stage 3b" and "v0.3.2 stage 3c" in Results), so it replaces v0.3.1 as the release candidate. Not covered by the rule and reported as they are: COCO CIDEr, MMBench and VQAv2 went down. One seed.

## Results

<!-- results:start -->
| Eval | SmolLM2-360M base | SmolVLM-256M | SmolVLM-500M | Cardinal stage 2 | Cardinal stage 3 | Cardinal stage 3b (v0.1) | v0.3 stage 2 | v0.3 stage 3b | v0.3.1 A/B top 4 | v0.3.1 A/B all 12 | v0.3.1 stage 3b | v0.3.2 stage 3c |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scanned pages, exact match (held out) | - | 69.0 | 78.7 | - | 1.2 | 40.1 | 1.0 | 40.0 | 42.7 | 44.2 | 58.8 | 61.3 |
| Scanned pages 1536 px, exact match | - | 63.2 | 76.2 | - | - | - | 0.7 | 45.9 | 47.4 | 51.1 | 68.0 | 69.6 |
| Charts and tables, relaxed (held out) | - | 38.8 | 43.5 | - | - | - | 12.1 | 39.3 | - | - | 40.1 | 50.9 |
| TextVQA | - | 39.7 | 45.3 | 11.9 | 15.9 | 18.2 | 13.3 | 19.6 | 19.3 | 20.3 | 21.5 | 35.0 |
| ChartQA, relaxed | - | 22.5 | 60.2 | 10.2 | 11.2 | 11.4 | 10.2 | 15.6 | - | - | 16.8 | 27.7 |
| VQAv2 | - | 60.6 | 64.4 | 56.1 | 55.4 | 53.9 | 57.6 | 58.0 | - | - | 56.8 | 55.4 |
| COCO captions, CIDEr | - | 14.6 | 81.0 | 81.8 | 83.9 | 77.6 | 100.8 | 97.1 | - | - | 98.7 | 81.0 |
| MMBench, circular | - | 26.0 | 43.9 | 0.3 | 0.6 | 1.8 | 0.0 | 16.4 | - | - | 26.1 | 24.2 |
| CV-Bench | - | 43.0 | 47.2 | 41.5 | 42.5 | 42.3 | 41.4 | 42.4 | - | - | 47.2 | 47.1 |
| ARC, text only (acc_norm mean) | 53.9 | 42.5 | 47.1 | 53.7 | 52.3 | 52.3 | - | 53.0 | - | - | 52.9 | 53.1 |
| Commit | 935f092* | 2f606f2 | ed1a544 | 935f092* | 2215cd2* | 607c803 | e7ebdc6 | 961cb76* | dbb79ed* | 6921040* | 961cb76 | 931bfa6* |

Generated by `make results` from runs/track_b_evals.jsonl and runs/text_only_evals.jsonl. * evaluated from a tree with uncommitted changes.
<!-- results:end -->

### How the external baselines are run

SmolVLM-256M and SmolVLM-500M (`eval/external_eval.py`) run on the same eval sets, with the same answer parsing and scoring as Cardinal. They get their own chat template and the instruct prompts from their model cards; `--plain-prompts` re-runs them with Cardinal's exact prompts. Their numbers here are lower than the ones in the SmolVLM paper (arXiv 2504.05299) on some tasks, TextVQA most of all, because the paper uses VLMEvalKit with its own prompts, answer normalization and image sizes. Compare columns inside this table, not with numbers from papers.

COCO CIDEr scores caption style as well as content: SmolVLM's captions start with "In this image we can see", which COCO references never do. Cardinal trained on COCO-style captions. Read the CIDEr row as "matches COCO caption style", not as caption quality.

### Commit ids

The commit ids in the table and in `runs/` refer to the development history, which is not part of this repo. The same applies to the `prereg-v0.2` tag named in the pre-registration. Each run's config, seed and data tag are in its folder under `runs/`.

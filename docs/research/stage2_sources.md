# Stage-2 instruction data: sources, licenses and a proposed mix

Date: 2026-11-25. Read dataset cards, READMEs, LICENSE files, papers, the HF API and the datasets-server `/size` endpoint. No datasets downloaded. One exception: the TextVQA val annotation file (`TextVQA_0.5.1_val.json`, 3.1 MB, no images) was fetched to the session scratchpad to count eval overlap. Nothing in `LICENSES.md` changes until the maintainer decides.

Rules applied (maintainer, Nov 25-26):
- Terms must allow training, publishing the weights and publishing derived data (or at least IDs/URLs). No NC, ND or "research only". A missing license counts as no permission.
- No text from a model whose terms restrict training competing models (OpenAI, Anthropic, Google Gemini/PaLM). Text from open-weight models under Apache or MIT is acceptable and named below. Llama-, DeepSeek- or Qwen-licensed outputs go to the maintainer.
- Scraped third-party images with no license: EXCLUDE or MAINTAINER DECIDES.

Row counts: FineVision subset rows from the card's `dataset_info` (`FV`), or `/size` where stated. A row is one image (or image set) with one or more turns.

Already approved for stage 2 (not repeated below): VQAv2 train on COCO license ids {4,5,7,8}, caption instructions (COCO, Open Images LN), Cauldron textvqa, clevr, plotqa, tat_qa, finqa, robut_wtq.

## 1. Aggregators

| Dataset | Rows | License | Verdict | Note |
| --- | --- | --- | --- | --- |
| HuggingFaceM4/FineVision | 185 subsets, 24.3M samples | per subset; prompts CC BY 4.0 | Use per subset (sections 2-6) | "Each of the publicly available sub-datasets present in FineVision are governed by specific licensing conditions. ... To the extent we have any rights in the prompts, these are licensed under CC-BY-4.0." (card) |
| lmms-lab/LLaVA-OneVision-Data | 3,938,627 (90 configs) | card: Apache-2.0 with a research-only clause | EXCLUDE (take upstream originals instead) | "We only allow the use of this dataset for academic research and education purpose." (card) |
| HuggingFaceM4/the_cauldron | see `sources.md` section 4 | per subset | unchanged except where noted below | |

FineVision subsets that are model output and therefore EXCLUDE regardless of upstream: every `(mathv360k)` subset (GPT-4V, arXiv 2406.17294), `CoSyn_400k_*` (Claude 3.5 Sonnet code + GPT-4o-mini QA), `allava_*`, `sharegpt4v(*)`, `sharegpt4o`, `lvis_instruct4v`, `laion_gpt4v`, `llavar_gpt4_20k`, `lrv_*`, `textocr(gpt4v)`, `infographic(gpt4v)`, `arxivqa`, `mmc_instruct`, `geo170k`, `mavis_math_metagen`, `olmOCR-mix-*`, `LLaVA_Instruct_150K`, `mimic_cgd`, `Unichart`. The `text_*` subsets are text-only and out of scope.

## 2. Documents and forms

| Dataset | Rows (images) | Text provenance | Text license | Images | Verdict | Reason | Quote |
| --- | --- | --- | --- | --- | --- | --- | --- |
| docling-project/DocLayNet | 80,863 pages | human layout labels | CDLA-Permissive-1.0 | public PDFs (finance, patents, manuals, laws, tenders, science), released by IBM under CDLA | OK | Whole dataset under a permissive data license. Gives layout tasks; QA must be built programmatically from boxes and text cells. | "License: CDLA-Permissive-1.0" (hf card; repo LICENSE) |
| PubTabNet (ibm-aur-nlp) | 568k+ table images | HTML matched automatically from PMC XML | CDLA-Permissive-1.0 | PMC Open Access commercial-use subset | OK | Permissive; keep per-article attribution | "Use of the images must abide by the PMC Open Access Subset Terms of Use" (github LICENSE.md) |
| FinTabNet (IBM) | ~90k tables | automatic | CDLA-Permissive (version not confirmed) | S&P 500 annual reports | OK, recheck | License quote is from a secondary source; the IBM page is deprecated | "license of the original FinTabNet dataset is CDLA-Permissive" (hf bsmock/FinTabNet.c) |
| TAT-DQA (FV tat_dqa) | 2,207 | human | CC BY 4.0 | financial report pages | OK | Permissive | "under the license of Creative Commons (CC BY) Attribution 4.0" (github NExTplusplus/TAT-DQA) |
| HuggingFaceM4/Docmatix | 1,273,215 rows, 2,444,750 images, 9.5M QA | Phi-3-small (MIT) over PDFA OCR text | MIT (card) | PDFA: SafeDocs Common Crawl PDFs (CC-MAIN-2021-31), no per-document license | MAINTAINER DECIDES | Text passes the model rule. Images are crawled third-party PDFs. | "use Phi-3-small (Abdin et al., 2024) to generate QA pairs" (arXiv 2408.12637); PDFA: "users should note Common Crawl's license and terms of use" (hf pixparse/pdfa-eng-wds) |
| HuggingFaceM4/DoclingMatix | 1,270,911 | Docmatix QA plus DocTags conversion; DocTags generator not stated | CDLA-Permissive-2.0 | same PDFA pages | MAINTAINER DECIDES | Same image issue; generator unstated | "constructed by augmenting Hugging Face's Docmatix" (hf card) |
| docvqa | 10,189 | human | not readable (RRC portal failed TLS) | UCSF Industry Documents Library | MAINTAINER DECIDES | Terms not read; third-party documents | "pages of documents downloaded from UCSF Industry Documents Library" (docvqa.org/datasets) |
| infographic_vqa | 4,394 (FV) | human | not found | web infographics | MAINTAINER DECIDES | No license found | not found |
| pdfvqa | 8,593 | generated from PMC page structure | not found | PubMed Central pages | MAINTAINER DECIDES | No dataset license | not found |
| sroie | 33,616 | human | not found | scanned receipts | MAINTAINER DECIDES | No license found | not found |
| handwriting_forms | 1,400 | not found | OpenRAIL tag | not found | MAINTAINER DECIDES | Empty card; OpenRAIL adds use restrictions | `license: openrail` (hf ift/handwriting_forms) |
| funsd | 194 | human | non-commercial research only | RVL-CDIP scans | EXCLUDE | NC | "solely for non-commercial, research and educational purposes" (FUNSD site) |
| slidevqa | 1,919 | human | NTT evaluation-only | SlideShare | EXCLUDE | Eval-only license | "SOFTWARE LICENSE AGREEMENT FOR EVALUATION" (github nttmdlab-nlp/SlideVQA) |
| visualmrc | 3,027 | human | evaluation license / none | web screenshots | EXCLUDE | No usable license | see `sources.md` 4c |
| ureader_qa / ie / kg / cap | 252,953 / 17,320 / 37,550 / 91,215 | UReader over DocVQA, InfoVQA, ChartQA, VisualMRC, TextVQA and others; LLaVA-OV re-annotation model not stated | code Apache-2.0; data inherits upstream | mixed | EXCLUDE | Includes unlicensed upstream sets; re-annotation model unknown | "applied the cleaning and re-annotation process" (hf LLaVA-OneVision-Data) |
| olmOCR-mix-0225 | 258,641 | gpt-4o-2024-08-06 | ODC-BY + OpenAI terms | crawled PDFs | EXCLUDE | GPT-4o output | "using gpt-4o-2024-08-06" (hf card) |
| pixmo-docs | 255,261 | Claude (code), GPT-4o mini (QA) | ODC-BY | renders of Claude code | EXCLUDE | Claude and OpenAI output | "using the Claude large language model to generate code ... GPT-4o mini to generate Q/A pairs" (hf card) |
| invoices_receipts, k12_printing, tal_ocr_eng, svrd | 3,013 / 256,636 / 256,646 / 4,396 | not found | not found | not found | EXCLUDE | No license or provenance | not found |

## 3. Charts and tables

| Dataset | Rows (images) | Text provenance | Text license | Images | Verdict | Reason | Quote |
| --- | --- | --- | --- | --- | --- | --- | --- |
| docling-project/SynthChartNet | FV 500,000 (full 1,981,157) | programmatic: chart rendered from a FinTabNet table, target is the table (OTSL) | CDLA-Permissive-2.0 | Matplotlib, Seaborn, Pyecharts renders | OK | Synthetic, no LLM. Record FinTabNet too. | `license: cdla-permissive-2.0`; "Using data from 90,000 tables sourced from the FinTabNet dataset" (hf card; arXiv 2503.11576) |
| mapqa | 37,417 | templates | CC BY-SA 4.0 | choropleth maps rendered by the authors from KFF data | OK (ShareAlike) | Permissive; derived data must be BY-SA | "licensed under a Creative Commons Attribution-ShareAlike 4.0" (github OSU-slatelab/MapQA) |
| clevr_math (FV copy) | 70,000 | templates | CC BY 4.0 (HF API), CC BY-SA in README | CLEVR renders | OK (already approved) | The Cauldron copy has null images (`LICENSES.md`); check whether the FineVision copy has images | HF API cardData `license: cc-by-4.0` |
| hitab | 2,500 | human | C-UDA 1.0 | statistical report tables | MAINTAINER DECIDES | Weights unrestricted; redistributed data must carry C-UDA | "The C-UDA does not impose any restriction with respect to the use, modification, or distribution of Results." (repo LICENSE) |
| figureqa | 100,000 | templates | MIT covers code only; data terms behind an MSR download page | synthetic Bokeh charts | MAINTAINER DECIDES | Data terms not readable by script | "FigureQA Code ... MIT License" (github Maluuba/FigureQA) |
| chartqa (train) | 18,265 | human + T5 (Apache) questions | GPL-3.0 | scraped Statista, Pew, OWID, OECD | MAINTAINER DECIDES | Text is fine; images scraped (Statista terms) | `license: gpl-3.0` (hf ahmed-masry/ChartQA) |
| vistext | 9,969 | synthetic L1 + human L2/L3 | GPL-3.0 | Statista via Chart-to-Text | MAINTAINER DECIDES | Scraped images | "VisText uses the Statista data scraped by Chart-to-Text" (github mitvis/vistext) |
| chart2text | 26,961 | scraped summaries | none | Statista, Pew | EXCLUDE | No license | repo has no LICENSE |
| dvqa | 200,000 | templates | CC BY-NC 4.0 | synthetic | EXCLUDE | NC | "Attribution-NonCommercial 4.0 International" (repo LICENCE) |
| Unichart | 611,925 | text-davinci-003, gpt-3.5-turbo, Flan-T5 distilled from them | none on card | scraped charts | EXCLUDE | OpenAI output; scraped images | "we prompted text-davinci-003 by providing the underlying data table" (arXiv 2305.14761) |
| ChartGemma | n/a | Gemini Flash-1.5 | GPL-3.0 (repo) | mixed | EXCLUDE | Gemini output | "We use Gemini Flash-1.5" (arXiv 2407.04172) |
| SciGraphQA | 295k | PaLM-2 | MIT | arXiv figures | EXCLUDE | PaLM-2 output | "created by using the Palm-2 API to generate dialogues" (hf card) |
| ArxivQA | 100,000 | GPT-4V | CC BY-SA 4.0 + OpenAI terms | arXiv figures | EXCLUDE | GPT-4V output | "GPT4V-generated VQA samples" (hf card) |
| mmc_instruct, lrv_chart | 168,178 / 1,776 | GPT-4 | CC BY-SA / BSD-3 | mixed | EXCLUDE | GPT-4 output | "prompting the language-only GPT-4" (arXiv 2311.10774) |
| TinyChartData, ReachQA | | gpt-3.5-turbo / gpt-4o | Apache-2.0 / MIT | | EXCLUDE | OpenAI output | "we prompt gpt-3.5-turbo to generate PoT answers" (arXiv 2404.16635) |
| robut_wikisql | 74,989 | RobuT perturbations | MIT / BSD-3 / CC BY-SA | rendered tables | MAINTAINER DECIDES (unchanged) | see `sources.md` 4b | |

## 4. Science diagrams, geometry and synthetic reasoning

No source in this category passes every rule. Candidates for the maintainer:

| Dataset | Rows | Text provenance | Text license | Images | Verdict | Reason | Quote |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ai2d / ai2d_merged (train) | 4,858 | human (AMT) | CC BY-SA (AI2 page, via search; page now redirects) | scraped from Google Image Search | MAINTAINER DECIDES | Unlicensed scraped images | "The images are collected by scraping Google Image Search" (arXiv 1603.07396) |
| geomverse | 9,303 | procedural, no LLM | no dataset license found | procedural | MAINTAINER DECIDES | Programmatic but unlicensed | "We procedurally create a synthetic dataset of geometry questions" (arXiv 2312.12241) |
| mavis_math_rule_geo | 99,986 | rule engine; GPT-4 wrote caption templates only | none | Matplotlib engine | MAINTAINER DECIDES | Mostly programmatic; templates from GPT-4; unlicensed | "GPT API is not involved in the automatic synthesis process of questions, answers, and CoT rationales" (arXiv 2407.08739) |
| raven | 42,000 | procedural | GPL-3.0 covers the generator code | procedural | MAINTAINER DECIDES | Only a code license. We could regenerate with the GPL code (output is not GPL). | "generated using the attributed stochastic image grammar" (repo README) |
| intergps / geo3k | 1,280 / 2,091 | human | MIT (repo), data license unstated | textbooks (likely) | MAINTAINER DECIDES | Unstated data license and image source | |
| datikz / datik | 47,441 / 220,537 | mixed; `datik` origin not found | Apache-2.0 repo; per-item mixed | arXiv TikZ | MAINTAINER DECIDES | Mixed per-source licenses; datikz includes GPT-4 drawings (`sources.md` 4c) | |
| scienceqa, tqa, iconqa, tabmwp | 4,976+19,208 / 2,749 / 27,307 / 22,722 | human | CC BY-NC-SA / CC BY-NC | textbooks, IXL, CK-12 | EXCLUDE | NC | "licensed under a Creative Commons Attribution-NonCommercial-ShareAlike 4.0" (github lupantech/ScienceQA) |
| diagram_image_to_text | 300 | unknown | none | unknown | EXCLUDE | No license or provenance | HF card blank |
| geo170k, mathv360k subsets, mavis_math_metagen, CoSyn diagram/math/circuit/chemical | | GPT-3.5 / GPT-4V / GPT-4 / Claude | | | EXCLUDE | Model output | see section 1 |

Option without new licenses: generate our own diagram data programmatically (Track A-style renders of labeled flow, food-web, cycle and geometry diagrams with templated QA, Apache-2.0). This needs code and a few hours of CPU; not costed here.

## 5. Text in images, screenshots and UI

| Dataset | Rows (images) | Text provenance | Text license | Images | Verdict | Reason | Quote |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TextOCR (textvqa.org/textocr) | 21,778 train / 3,124 val / 3,232 test images | human word boxes and transcriptions | CC BY 4.0 (via search; site renders in JS) | Open Images, CC BY 2.0 | OK, train split only | Permissive. **Val images are TextVQA val images**: never train on TextOCR val. | "All images are licensed under CC BY 2.0" (arXiv 2105.05486) |
| docling-project/SynthCodeNet | FV 499,983 | code from permissively licensed sources (The Stack) rendered to images | CDLA-Permissive-2.0 | synthetic renders | OK | Synthetic. The Stack's attribution and opt-out terms carry over. | "Text data was sourced from permissively licensed sources" (hf card) |
| synthdog (naver-clova-ix) | FV 500,000; synthdog-en /size 65,983 | English Wikipedia text (CC BY-SA) | no dataset license; Donut code MIT | backgrounds sampled from ImageNet | MAINTAINER DECIDES as released; OK if we regenerate | ImageNet backgrounds and no data license. Regenerating with the MIT generator, Wikipedia text and our license-clean COCO/Open Images backgrounds gives programmatic, clean data. | "Background image is sampled from ImageNet" (arXiv 2111.15664) |
| vikhyatk/lnqa (FV lnqa) | 302,780 | Mixtral-8x7B (Apache-2.0) over human Localized Narratives | CC BY 4.0 | Open Images (CC BY 2.0 per metadata) | OK | Open-weight Apache generator; natural-photo QA (listed here because it fills the general category) | "Using Mixtral-8x7B to extract a list of facts ... Utilize only open-source datasets and models to ensure clean licensing." (vikhyat.net/posts/2024-08-17-lnqa.html) |
| cocotext | 16,169 | human | CC BY 4.0 | COCO, per-image Flickr license | MAINTAINER DECIDES (likely OK after the {4,5,7,8} filter) | Same policy as COCO | "licensed under a Creative Commons Attribution 4.0 License" (COCO-Text site, via search) |
| latexformulas | 552,340 | scraped arXiv formulas + im2latex | OpenRAIL | rendered | MAINTAINER DECIDES | OpenRAIL use restrictions; arXiv licenses vary | |
| hw_squad | 20,457 | SQuAD (CC BY-SA) in handwriting fonts | none | synthetic | MAINTAINER DECIDES | No dataset license | |
| SynthFormulaNet | FV 499,997 | permissive LaTeX plus MathWriting | CDLA-P-2.0 on card | renders | EXCLUDE | Includes MathWriting (CC BY-NC-SA 4.0), not separable | "also includes the mathwriting dataset" (hf card) |
| st_vqa | 17,247 | human | not found | includes ImageNet, VizWiz | EXCLUDE (unchanged) | | |
| est_vqa, iiit5k, wordart, imgur5k, ocrvqa, rendered_text | | | none / NC | | EXCLUDE | No license or NC (imgur5k CC BY-NC 4.0) | |
| Rico (interactionmining.org) | 66k+ screens | n/a | n/a | Play Store screenshots; terms limit sharing to people who accept them | MAINTAINER DECIDES | Blocks every Rico-based set | "The screenshots contained in the Rico dataset may contain copyrighted work" (/archive/rico/copyright.txt) |
| screen2words | 112,085 summaries / 22,417 screens (FV 15,730) | human | none in repo | Rico | MAINTAINER DECIDES | No text license; Rico images | |
| screen_qa (original split) | ~86k QA / ~35k screens (FV 80,761) | human | CC BY 4.0 | Rico | MAINTAINER DECIDES | Text clean; Rico images. Short and Complex splits are model-generated eval sets: EXCLUDE. | "The answers data was produced automatically by a model" (README, about the Short split) |
| widget-caption, RICO-SCA | not counted | human / programmatic | CC BY 4.0 / Apache-2.0 | Rico | MAINTAINER DECIDES | Rico images | "the dataset is licensed under CC BY 4.0" (widget-caption README) |
| screen_annotation, ScreenSpot, GroundUI-18K | | | | | EXCLUDE | Released as eval sets ("please do not use it for training", GroundUI card) | |
| aguvis-stage-1 | 458,957 | includes GUIAct GPT-4V/human | Apache-2.0 | scraped screenshots | EXCLUDE | GPT-4V text | "GUIAct web-single GPT-4V/Human 67k" (arXiv 2406.11317) |
| websight | v0.2 1,922,671 (FV 10,000) | ideas: Mistral-7B-Instruct (Apache); HTML: DeepSeek-Coder-33B-Instruct | CC BY 4.0 | Playwright renders | MAINTAINER DECIDES | DeepSeek model license carries its use restrictions to models trained on its synthetic data | DeepSeek LICENSE-MODEL "Derivatives" includes "methods based on the generation of synthetic data by the Model for training the other model" |

## 6. Multi-turn conversation

### Human visual dialog

| Dataset | Rows | Provenance | Text license | Images | Verdict | Quote |
| --- | --- | --- | --- | --- | --- | --- |
| VisDial v1.0 (visualdialog.org) | 123,287 train / 2,064 val / 8,000 test dialogs, 10 rounds each | two humans chatting on AMT | CC BY 4.0 | train: COCO train2014 + val2014; val/test: Flickr | OK for text; images under the existing COCO filter | "Visual Dialog annotations and this website are licensed under a Creative Commons Attribution 4.0 International License" (visualdialog.org) |
| GuessWhat?!, PhotoBook, Image-Chat | | human | data license not found | COCO / YFCC100M | MAINTAINER DECIDES (default out) | not found |
| MMDialog | | social media | non-commercial | | EXCLUDE | "You should only use this access for non-commercial purposes." (README) |

VisDial sizing: train covers all 123,287 COCO 2014 images. Applying the license filter at the rate seen on train2017 (30,836 of 118,287 kept, 26%) gives about **32k dialogs (320k turns)**. Then drop every dialog on a COCO val2017 image (our caption eval and the VQAv2 eval subset; val2017 is inside val2014) and every dialog on a VQAv2 val2014 image that is in the eval text set. Decontaminate by COCO image id, then sha256/pHash as usual. Estimate after drops: **25-30k dialogs**. This is an estimate; count before download.

### Programmatic multi-turn from sources with several QAs per image

Stage-2 rows already hold every turn for an image (`max_qa_turns: 8` in `configs/pipeline_stage2.yaml`), so these are multi-turn rows of independent questions. They do not teach reference to earlier turns.

| Source | Questions / images | Rows with 2+ turns (estimate) |
| --- | --- | --- |
| VQAv2 train, COCO ids {4,5,7,8} | ~5.4 questions per image (443,757 / 82,783); ~21.6k kept train2014 images (70% of the 30,836 kept train2017 images) | ~21k rows, ~115k questions |
| TextVQA train | 34,602 / 21,953 | 12,649 rows with 2 questions |
| CLEVR | ~10 per image | 70,000 |
| PlotQA | ~90 per chart (capped at 8) | 157,070 |
| MapQA, robut_wtq, SynthChartNet (table + derived QA) | several per image | most rows |

Turning these into conversations: order the turns, add a caption turn first for photos, and for charts and tables add follow-up templates generated from the same data ("Which is larger?" then "By how much?"). This is programmatic and needs no model. Count: about 280k rows with 2 or more turns among approved sources, before the mix down-sampling.

## 7. Eval suite additions

### 7a. TextVQA val

- License: "Data is available under CC BY 4.0 license." (textvqa.org/dataset). Images: Open Images, CC BY 2.0.
- Size: 5,000 questions on 3,166 images (counted from `TextVQA_0.5.1_val.json`; `lmms-lab-encoder/textvqa` validation is 5,000 rows, 920 MB parquet).
- Split: **all 3,166 val images are Open Images train images** (all found in `train-images-boxable-with-rotation.csv`, none in the validation CSV). TextVQA and TextCaps train and val both draw from Open Images train.
- Overlap with our training data (counted locally, ImageID and Flickr photo id):

| Training source | Overlapping TextVQA val images |
| --- | --- |
| Open Images Localized Narratives train (stage 1 pool, and the Cauldron LN subset) | **964 by ImageID** |
| Same Flickr photo under a different Open Images ImageID | 0 |
| TextCaps train | 0 |
| COCO train2017 (Flickr photo id) | **3** |
| Cauldron textvqa (train split only) | 0 by construction |
| TextOCR val | ~3,124 (TextOCR val = TextVQA val images) |
| lnqa (Open Images, no ImageID in the FineVision copy) | unknown; pHash needed |

- Decontamination: add the 3,166 ImageIDs and their Flickr photo ids to the eval manifest. Drop any training row whose ImageID or Flickr id matches (stage 1 LN rows included, so stage 1 must be re-checked before TextVQA val numbers are reported). Use only TextOCR train. Run sha256 and pHash against all sources, which covers rows without an ImageID (lnqa, Cauldron LN). Add the 5,000 questions to the 13-gram check.
- Eval time: short-answer generation (up to ~10 new tokens), VQA accuracy against 10 answers. Estimate on one A100, batch 64: 2-4 minutes plus a 920 MB download. On the 8 GB M3: about 15-25 minutes (estimate, not measured).

### 7b. One document or chart QA set

| Set | Size | License | Informative at 224 px? |
| --- | --- | --- | --- |
| ChartQA test | 2,500 (1,250 human, 1,250 augmented; 625 + 987 charts), 69-73 MB | `license: gpl-3.0` (huggingface.co/datasets/HuggingFaceM4/ChartQA, ahmed-masry/ChartQA) | Partly. Bar heights, trends, colors and largest/smallest questions survive 224 px; small tick labels do not. Same task family as PlotQA in training. |
| AI2D test | 3,088 MC, 139 MB | CC BY-SA annotations (AI2 page via search, not re-read); images scraped from Google Image Search | Yes for structure (arrows, labels positions, MC). Letter-logit scoring. License quote is weaker. |
| DocVQA val | 5,349, 1,056 MB | RRC terms not read; `lmms-lab-encoder/DocVQA` card says apache-2.0 (mirror, not upstream) | No. Document text is unreadable at 224 px without tiling; scores would sit near zero. |
| InfographicVQA val | 2,801, 266 MB | not found | No, same reason. |
| OCRBench (echo840) | 1,000 | not checked | Mixed. |

Recommendation: **ChartQA test**. It has the clearest license label, it is small, it is in the task family we train on (PlotQA, SynthChartNet, MapQA), and part of it stays answerable at 224 px. Report the human and augmented splits separately with relaxed accuracy (5% numeric tolerance). Use it for eval only and never redistribute the images (GPL-3.0 and scraped charts). Hash its images into the eval manifest. Estimate: 1-2 minutes on an A100, about 10 minutes on the M3. AI2D test is the second choice if the maintainer accepts the search-sourced license quote. Skip DocVQA and InfographicVQA until the model tiles images.

## 8. Proposed stage-2 mix (~500k rows)

Rows are images with their turns, after decontamination. "Approved" = already in `LICENSES.md`; "OK" = passes the rules here and needs the maintainer's approval before it goes into `LICENSES.md`. Nothing marked MAINTAINER DECIDES is in the mix.

| Category | Source | Status | Available | Proposed rows |
| --- | --- | --- | ---: | ---: |
| Natural photos | COCO train {4,5,7,8}: caption + VQAv2 turns | Approved | 30,714 | 27,800 |
| Natural photos | Open Images LN caption instructions | Approved | 80,000 fetched | 39,000 |
| Natural photos | lnqa (Mixtral-8x7B QA over LN) | OK | 302,780 | 40,000 |
| **Natural photos total** | | | | **106,800** |
| Documents and forms | PubTabNet (table to HTML, cell QA) | OK | 568k | 45,000 |
| Documents and forms | FinTabNet | OK, recheck license | ~90k | 20,000 |
| Documents and forms | DocLayNet (programmatic layout QA) | OK | 80,863 | 15,000 |
| Documents and forms | TAT-DQA | OK | 2,207 | 2,200 |
| Documents and forms | tat_qa, finqa (Cauldron) | Approved | 2,199 + 5,276 | 7,400 |
| **Documents total** | | | | **89,600** |
| Charts and tables | SynthChartNet (chart to table) | OK | 500,000 (FV) | 50,000 |
| Charts and tables | PlotQA | Approved | 157,070 | 35,000 |
| Charts and tables | MapQA | OK (BY-SA) | 37,417 | 25,000 |
| Charts and tables | robut_wtq | Approved | 38,246 | 25,000 |
| **Charts and tables total** | | | | **135,000** |
| Diagrams and synthetic reasoning | CLEVR | Approved | 70,000 | 30,000 |
| Diagrams and synthetic reasoning | CLEVR-Math (FineVision copy, if images present) | Approved | 70,000 | 20,000 |
| **Diagrams total** (no real science diagrams; see section 4) | | | | **50,000** |
| Text in images | TextVQA train | Approved | 21,953 | 21,900 |
| Text in images | TextOCR train (read all text, find a word) | OK | 21,778 | 21,700 |
| Text in images | SynthCodeNet (code OCR) | OK | 499,983 | 20,000 |
| Text in images | synthdog-style renders, regenerated by us | OK if regenerated | unlimited | 30,000 |
| **Text in images total** (no UI: all UI sets depend on Rico) | | | | **93,600** |
| Multi-turn | VisDial v1.0 train, COCO {4,5,7,8}, decontaminated | OK (text), COCO filter | ~25-30k | 27,000 |
| **Multi-turn total** (plus ~280k programmatic multi-turn rows inside the other categories) | | | | **27,000** |
| **Total** | | | | **502,000** |

Share per category:

| Category | Rows | Share |
| --- | ---: | ---: |
| Natural photos | 106,800 | 21.3% |
| Documents and forms | 89,600 | 17.8% |
| Charts and tables | 135,000 | 26.9% |
| Diagrams and synthetic reasoning | 50,000 | 10.0% |
| Text in images | 93,600 | 18.6% |
| Multi-turn dialog | 27,000 | 5.4% |
| Total | 502,000 | 100% |

Notes on the mix:
- Natural photos drop from about two thirds of the current stage 2 to about a fifth (plus VisDial, which is also photos: 26.7% photos in total). Cardinal's captions depend on photo quality, so the stage-2 ablation should compare this mix with the current photo-heavy one on COCO CIDEr and CV-Bench.
- Document rows at 224 px train layout and table structure more than reading. Table crops (PubTabNet, FinTabNet) are small enough to stay partly legible.
- Gaps: real science diagrams and UI screenshots. Filling them needs an maintainer decision on AI2D, Rico-based sets or Docmatix, or our own programmatic generators.
- If the maintainer approves Docmatix (Phi-3-small text, crawled PDF images), 30-50k rows of it would be the strongest addition to the documents category.

## 9. Open for the maintainer

1. Docmatix / DoclingMatix: MIT-licensed Phi-3-small text over Common Crawl PDFs with no per-document license.
2. Rico and every Rico-based UI set (screen2words, screen_qa original split, widget-caption, RICO-SCA).
3. AI2D train (scraped images), and AI2D test as a second eval.
4. FigureQA (data terms behind the MSR download page), geomverse, mavis_math_rule_geo, raven, hitab (C-UDA), chartqa train and vistext (scraped Statista images), cocotext (COCO filter), sroie, pdfvqa, hw_squad, latexformulas (OpenRAIL), WebSight (DeepSeek license).
5. Ai2 cards add "intended for research and educational use" under ODC-BY. That reads as guidance, not a license term; it affects only PixMo sets, none of which are in the mix.
6. BY-SA sources (MapQA, CLEVR-Math, robut_wtq, Wikipedia text in synthdog renders) make the derived dataset share-alike.
7. Pages that could not be read by script and should be checked by hand: rrc.cvc.uab.es (DocVQA, InfographicVQA, ST-VQA, SROIE terms), textvqa.org/textocr (license quote taken via search), the FigureQA MSR download page, the IBM FinTabNet page.

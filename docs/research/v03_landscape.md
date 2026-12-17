# v0.3 landscape: rivals, language model, data licenses

Research date: 2026-12-03. Web sources only; nothing was downloaded or run. Every score below is a published number from the cited source, not a Cardinal run. Scores from different sources use different harnesses, prompts and image resolutions, so they are not directly comparable. A claim in the README needs our own runs of each rival in one harness.

Current Cardinal: 451M params (SigLIP2 base 224, frozen; pixel-shuffle MLP; SmolLM2-360M).

## 1. Rivals at or under ~1B total params

### 1.1 Table

OCRBench is on the 0-1000 scale. "VEK" = VLMEvalKit. "-" = not published in the source read.

| Model | Total params | Release | License | TextVQA | ChartQA | OCRBench | MMBench | DocVQA | Other | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B | 0.9B (0.8B LM) | Feb 2026 | Apache-2.0 | - | - | 791 (non-thinking) / 745 (thinking) | 68.0 / 69.9 (EN-DEV v1.1) | - | MMMU 47.4/49.0, MMStar 55.9/58.3, AI2D 68.7/69.9 | huggingface.co/Qwen/Qwen3.5-0.8B (card, Qwen's own harness) |
| InternVL3.5-1B | 1.1B (InternViT-300M + Qwen3-0.6B) | Aug 2025 | Apache-2.0 | 71.5 (val) | 77.7 | 795 | 69.9 (v1.1 EN) | 85.6 (test) | MMStar 51.9, MMMU 44.2, AI2D 71.1 | arXiv 2508.18265 (mostly VEK) |
| InternVL3-1B | 0.9B (InternViT-300M + Qwen2.5-0.5B) | Apr 2025 | Card metadata Apache-2.0, README says MIT | 74.1 (val) | 75.3 | 790 | 69.9 (v1.1 EN) | 81.9 (test) | MMStar 51.5, MMMU 43.4 | arXiv 2504.10479 (mostly VEK) |
| LFM2.5-VL-450M | ~450M (350M LM + SigLIP2 NaFlex base 86M) | 2026-04-08 | LFM Open License v1.0 (commercial use only under $10M annual revenue) | - | - | 684 | 60.91 (dev en) | - | MMStar 43.0, RealWorldQA 58.4, InfoVQA 43.0, MMMU 32.7 | liquid.ai/blog/lfm2-5-vl-450m (VEK) |
| LFM2-VL-450M | ~450M | 2025 | LFM Open License v1.0 | - | - | 657 | 56.27 (dev en) | - | MMStar 40.9 | same blog; HF card |
| SmolVLM-500M | 0.5B (SigLIP base + SmolLM2-360M) | Jan 2025 | Apache-2.0 | 60.2 | 62.8 | 610 | 52.32 (dev en, Liquid's VEK run of SmolVLM2-500M) | 70.5 | MMMU 33.7, MMStar 38.3, AI2D 59.2; 1.2 GB RAM batch 1 | arXiv 2504.05299 Table 1 (VEK, longest edge 1920 px) |
| SmolVLM-256M | 0.26B | Jan 2025 | Apache-2.0 | 50.2 | 55.6 | 526 | - | 58.3 | MMMU 29.0; 0.8 GB RAM | arXiv 2504.05299 |
| SmolVLM2-500M | 0.5B | Feb 2025 | Apache-2.0 | - | - | 609 | 52.32 | - | Video-MME 42.2 | HF card; Liquid blog |
| Granite-Docling-258M | 0.26B (SigLIP2 base 512 + Granite 165M) | 2025-09-17 | Apache-2.0 | - | - | 500 | - | - | Document conversion: full-page OCR F1 0.84, FinTabNet TEDS 0.96. Not a chat VQA model. | huggingface.co/ibm-granite/granite-docling-258M |
| Florence-2-large / base | 0.77B / 0.23B | Jun 2024 | MIT | 73.5 (test-dev, fine-tuned "-ft" variant only) | - | - | - | - | COCO CIDEr 135.6 zero-shot (large), VQAv2 81.7 (ft) | huggingface.co/microsoft/Florence-2-large |
| Moondream 0.5B | 0.5B | 2024-12-05 | Apache-2.0 | - | - | - | - | - | No published scores found. Vendor calls it a distillation target for edge use. ~1 GB RAM at int8. | moondream.ai/blog/introducing-moondream-0-5b |
| Moondream 2 (2025-06-21) | 1.9B | 2025 | Apache-2.0 | 76.3 (2025-04-15 rev) | 77.5 | 612 (2025-03-27 rev) | - | 79.3 | Over 1B: reference only | huggingface.co/vikhyatk/moondream2 |

Out of class (listed so the README does not have to explain their absence): PaliGemma / PaliGemma 2 (3B+, Gemma terms), Qwen3-VL-2B, Gemma 4 E2B (~2B effective, Apache-2.0 since 2026-04-02), Cohere North Micro Vision (2.4B, Apache-2.0, 2026), LightOnOCR-2-1B (1B OCR-only, 2026), PaddleOCR-VL and GLM-OCR (~0.9B, OCR/parsing specialists, not general VQA). Moondream 3 is a 9B MoE under BSL 1.1 (secondary source).

No 2026 release in the 256M-500M range other than LFM2.5-VL-450M was found. Hugging Face has not released a SmolVLM3 (secondary source, Nov 2026).

### 1.2 8 GB Mac

All models in the table fit in 8 GB in bf16 (under ~2.5 GB of weights). Practical notes:
- SmolVLM, InternVL3/3.5, Florence-2, Granite-Docling: run with transformers on MPS; SmolVLM and InternVL also have MLX and llama.cpp ports.
- Qwen3.5-0.8B uses a new hybrid attention design and a 248k vocabulary. Runtime support in MLX/llama.cpp was not verified. transformers support is stated on the card.
- InternVL tiles images (up to 12 x 448 px tiles); at max tiles, memory and latency grow. Fix the tile count when comparing.
- LFM2.5-VL-450M: ships transformers and llama.cpp/GGUF builds (per vendor).

### 1.3 Recommended comparison set

A "best in class under 1B" claim must beat, in our harness, on TextVQA val, ChartQA test, OCRBench, MMBench dev (CircularEval), plus our held-out synth_pages and COCO CIDEr:

1. **Qwen3.5-0.8B** (0.9B, Feb 2026). The current strongest under 1B by published numbers: OCRBench 791, MMBench ~68-70. This is the model to beat.
2. **InternVL3.5-1B** (1.1B). Slightly over 1B; include and state the size. OCRBench 795, ChartQA 77.7.
3. **LFM2.5-VL-450M** (450M, Apr 2026). The strongest model at Cardinal's size. Running it for evaluation is allowed under its license; we cannot build on it.
4. **SmolVLM-500M** (and SmolVLM-256M). Closest architecture and the fully open baseline.
5. **Granite-Docling-258M**, only for page transcription on synth_pages (it is a converter, not a VQA model).

Flags:
- Florence-2 is a task-prompt model, not a chat model. Its TextVQA/VQAv2 numbers come from a fine-tuned variant. It cannot run MMBench or ChartQA zero-shot fairly. Report COCO CIDEr only, or leave it out.
- Moondream 0.5B has no published benchmark numbers to cite; we would have to run it ourselves.
- Qwen3.5-0.8B and InternVL were trained on DocVQA, ChartQA train and many more sets. Our training excludes DocVQA/InfoVQA and ChartQA train (GPL). The comparison is fair in harness but not in data. State this.
- Honest expectation: Qwen3.5-0.8B and InternVL3.5-1B score ~790 on OCRBench and ~70 on MMBench with tens of millions of training samples and far larger budgets. A model on this budget at ~0.5-0.7B is unlikely to beat them overall. Claims that a logged run could support: "best fully open (weights + data + code) VLM under 1B", or "best under 500M" against LFM2.5-VL-450M and SmolVLM-500M. Decide the claim before the runs (pre-registration rule).

## 2. Language model

| Model | License | Extra terms on derived weights | Params (non-embedding) | Context | Vocab | Published scores | Pretraining data public | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-360M (current) | Apache-2.0 | None | 362M | 8K | 49,152 | HellaSwag 54.5, ARC avg 53.0, MMLU-cloze 35.8, GSM8K 5-shot 3.2 (lighteval, 0-shot unless noted) | Yes (SmolLM corpus, FineWeb-Edu, etc.) | huggingface.co/HuggingFaceTB/SmolLM2-360M |
| Qwen3-0.6B-Base | Apache-2.0 | None | 0.6B (0.44B) | 32K | 151,669 | MMLU 52.8, MMLU-Redux 51.3, GSM8K 59.6, MATH 32.4, EvalPlus 36.2 | No (36T tokens, undisclosed) | arXiv 2505.09388 Table 8; HF card |
| Qwen2.5-0.5B | Apache-2.0 | None | 0.49B (0.36B) | 32K | 151,646 | MMLU 47.5, GSM8K 41.6 (Qwen report); SmolLM2 card's lighteval: ARC avg 45.4, GSM8K 33.4 | No | HF card; arXiv 2505.09388 |
| Qwen3.5-0.8B | Apache-2.0 | None | 0.8B LM inside a 0.9B VLM | 262K | 248,320 | MMLU-Redux 48.5, MMLU-Pro 29.7 (non-thinking) | No | HF card |
| Granite-4.0-350M (dense) / H-350M | Apache-2.0 | None | 350M / 340M | 32K | not stated on card | MMLU 5-shot 33.1 / 36.1, GSM8K 8-shot 24.1 / 24.4, BBH 32.2 | No ("open-source and proprietary data") | huggingface.co/ibm-granite/granite-4.0-350m-base, released 2025-10-28 |
| Gemma 3 270M | Gemma Terms of Use | Yes, see below | 270M (~170M of it embeddings) | 32K | 262k | HellaSwag 40.9, ARC-c 29.0, ARC-e 57.7, PIQA 67.7 | No (6T tokens) | huggingface.co/google/gemma-3-270m |
| LFM2-350M / LFM2.5 small | LFM Open License v1.0 | Yes: commercial rights end above $10M annual revenue, including for derivatives | 350M | 32K | - | - | No | liquid.ai/lfm-license |
| OLMo 2 1B | Apache-2.0 | None | 1B | 4K | ~100k | - | Yes | Over the size range; listed as the fully open alternative |

License notes:
- **Qwen**: Qwen2.5-0.5B, Qwen3-0.6B and Qwen3.5-0.8B are tagged Apache-2.0 on their cards. Other Qwen2.5 sizes are not: Qwen2.5-3B uses the Qwen Research License (non-commercial) and Qwen2.5-72B uses the Qwen License (100M MAU threshold). Check the tag on the exact repo and revision we pin. Using Qwen weights is a different question from the maintainer's rule against Qwen-generated data. The Base checkpoint avoids Qwen's post-training data; the Instruct checkpoint is trained on Qwen-generated data.
- **Gemma 3**: Gemma Terms of Use require derivatives to carry the use restrictions and the Prohibited Use Policy, which Google can update, and Google may restrict use. That is a restrictive extra term. Gemma 4 moved to Apache-2.0 on 2026-04-02, but its smallest model is ~2B effective. Gemma 3 270M stays under Gemma terms.
- **LFM**: revenue cap applies to derivatives. Not compatible with the project's license rule.

### Recommendation: Qwen3-0.6B-Base

Reasons:
- Apache-2.0 with no extra terms.
- Strongest published text scores at this size by a wide margin: MMLU 52.8 vs ~36 (cloze) for SmolLM2-360M, GSM8K 59.6 vs 3.2. The text-only use case (README promise) and the ARC forgetting check both benefit.
- 32K context helps multi-page documents and tiled images.
- Proven as a VLM base: InternVL3.5-1B is InternViT-300M + Qwen3-0.6B and reaches OCRBench 795.
- Standard dense architecture: supported in transformers, MLX and llama.cpp. Fits in 8 GB easily.

Costs and risks:
- Total model grows to ~0.7B (SigLIP2 base ~93M + 0.6B + connector). About 1.5x the compute per token of SmolLM2-360M. Re-estimate stage costs before any run.
- 151,669-token vocabulary: ~155M of the 0.6B are embeddings (tied).
- Pretraining data is not public. Cardinal loses "every component trained on open data". If that property is the claim (see 1.3), keep SmolLM2-360M or consider OLMo 2 1B.
- Run the LM-only ARC/MMLU check in our harness before switching; the published numbers above are Qwen's.

Runner-up: Granite-4.0-350M (Apache-2.0, same size class as SmolLM2), but its published MMLU and GSM8K are far below Qwen3-0.6B and its data is undisclosed. Not recommended: Gemma 3 270M (terms), LFM (terms), Qwen3.5-0.8B (already a VLM, so "built from scratch" no longer holds; 248k vocab; runtime support unverified).

## 3. Data licenses

Maintainer rules applied: no Claude/GPT/Gemini/Llama-3.1/Qwen-generated text unless the maintainer decides otherwise (PixMo-Cap `caption` was excluded for being Claude output); DocVQA and InfographicVQA out of training and eval; terms must allow publishing derived data and weights. Earlier Cauldron findings are in `docs/research/sources.md` section 4 and not repeated in full.

| Dataset | Dataset license / terms | Underlying images and their terms | Text generated by | Verdict |
| --- | --- | --- | --- | --- |
| Docmatix (HuggingFaceM4) | Card tag MIT; no license text | PDFA (pixparse/pdfa-eng-wds): PDFs from SafeDocs CC-MAIN-2021-31 (Common Crawl). PDFA card names no license; points to Common Crawl and Digital Corpora terms. Individual PDFs are third-party copyrighted documents. | Phi-3-small-8k-instruct (MIT) from PDFA OCR text | **Unclear.** Generator is fine. Page images are web PDFs with no per-document license. Same position as LAION-style data. Maintainer decides. |
| PixMo-Docs (allenai) | ODC-BY-1.0, "research and educational use" per Ai2 guidelines | Rendered from code written by Claude (Anthropic terms) | Claude (code), GPT-4o mini (QA, OpenAI terms) | **No** under the maintainer's rule (same reason as PixMo-Cap). The card itself points to CoSyn-400K, which has the same Claude + GPT-4o-mini provenance: also no. |
| PixMo-Cap | ODC-BY-1.0; `caption` field Claude output | Web image URLs | Human speech transcripts; Claude caption | Already decided: `caption` EXCLUDED, `transcripts` PENDING. |
| PixMo-CapQA | ODC-BY-1.0 | Web image URLs | Claude | Already EXCLUDED. |
| The Cauldron, document/chart/table subsets | Prompts CC BY 4.0; each subset under its own license | per subset | mostly human or templated | OK: plotqa (CC BY 4.0), tat_qa (CC BY 4.0), finqa (MIT / CC BY 4.0), robut_wtq (MIT over CC BY-SA 4.0), multihiertt (MIT; gives no rows), mapqa (CC BY-SA 4.0). Conditional: hitab (C-UDA 1.0, weights OK, data must pass C-UDA on), robut_wikisql (BSD-3 + CC BY-SA). No: docvqa (maintainer exclusion), infographic_vqa (maintainer exclusion), chartqa (GPL-3.0 over Statista/Pew; also eval), chart2text (no license, Statista), vistext (GPL-3.0 over Statista), dvqa (CC BY-NC 4.0), figureqa (no data license found), visualmrc (evaluation-only licence), ocrvqa (fair use, academic only), st_vqa (no license), rendered_text (no license, partly InstructGPT text), screen2words (no license), tabmwp (CC BY-NC-SA), ai2d (Google Image Search images), datikz (mixed, GPT-4), websight (Mistral + DeepSeek output), iam (non-commercial), robut_sqa (conflicting labels). |
| DocStruct4M (mPLUG) | Card tag Apache-2.0; card is empty | Aggregated from UReader/DocOwl sources, which include DocVQA, InfoVQA, ChartQA, TextVQA, VisualMRC and others | mixed | **No.** Contains maintainer-excluded sets and eval sets; no per-source provenance on the card. |
| ChartGemma (ahmed-masry) | No explicit license in paper; authors release images "where licenses allow" | 122,857 charts: PlotQA, ChartFC, Statista, Pew, OECD, OWID, ChartCheck (Wikipedia), WebCharts | Gemini Flash-1.5 (Google terms restrict using output to build competing models; the paper's limitations section notes commercial restrictions) | **No.** Generated by Gemini; images overlap ChartQA's source sites; uses ChartQA train for program-aided data. |
| ChartQA train | GPL-3.0 (HF card) | Statista, Pew, OWID, OECD scrapes | Human + T5-generated questions | **No.** Also our eval set: training on its train split puts us on the test distribution. |
| PlotQA | CC BY 4.0 ("All the datasets created as part of this work are released under a CC-BY-4.0 license") | Synthetic plots from World Bank, Open Government Data and similar statistics | Templates | **OK.** Already approved (Cauldron copy). |
| FigureQA (Maluuba/Microsoft) | No data license found (repo license covers code) | Synthetic figures | Templates | **Unclear.** Low risk (synthetic); maintainer may revisit. Same as earlier finding. |
| DVQA | CC BY-NC 4.0 | Synthetic bar charts | Templates | **No** (non-commercial). |
| ArxivQA (MMInstruction) | CC BY-SA 4.0 plus "should abide by the policy of OpenAI" | arXiv figures; each paper has its own license, many arXiv's non-exclusive licence only | GPT-4V | **No.** OpenAI output, and figure rights unclear. |
| SciCap | CC BY-NC-SA 4.0, "only for non-commercial use" | arXiv CS figures 2010-2020 | Captions written by paper authors | **No** (non-commercial). |
| TextCaps | CC BY 4.0 | Open Images v3 (listed CC BY 2.0, no per-image warranty) | Human | **OK.** Already in stage 1. Uses TextVQA images: TextCaps val/test images are TextVQA val/test images. Train only, decontaminate against TextVQA val. |
| ST-VQA | No license found (RRC portal) | COCO-Text, ImageNet (non-commercial), VizWiz, IIIT Scene Text, Visual Genome, ICDAR | Human | **No.** No license; ImageNet terms; COCO images overlap VQAv2/COCO evals. |
| OCR-VQA | "Fair use for academic purposes" | Amazon book covers | Templates over metadata | **No.** |
| LLaVAR | CC BY-NC 4.0 | LAION images (web, no license) | Text-only GPT-4 | **No.** |
| SynthDoG data (synthdog-en etc.) | Code MIT (NAVER); released datasets carry no license tag | Backgrounds sampled from ImageNet; paper textures from photos the authors collected; text from Wikipedia (Donut paper, App. A.2) | Programmatic | **No** for the released sets (ImageNet backgrounds). **OK** to run the MIT generator ourselves with our own backgrounds (plain paper colors, CC0 textures) and Wikipedia text (CC BY-SA: derived data becomes BY-SA). Our `pipeline/synth_pages.py` already covers this use. |
| RVL-CDIP / IIT-CDIP / IDL (pixparse/idl-wds) | RVL-CDIP card "other", points to UCSF terms; idl-wds license field "idl-train" with no text | UCSF Industry Documents Library (tobacco litigation documents). Copyright stays with the original rights holders. DocVQA images come from the same library. | Labels human; IDL OCR by AWS Textract | **Unclear.** No clear grant to publish derived data. Also shares the source with DocVQA, which the maintainer excluded. Keep out unless the maintainer decides. |
| PubTabNet | CDLA-Permissive-1.0 | PMC Open Access commercial-use subset | Matched from PMC XML | **OK.** Already approved. Keep per-article attribution. |
| FinTabNet | CDLA-Permissive (version not confirmed from a primary source) | S&P 500 annual reports | Matched from PDF | **Unclear / excluded** as before. SynthChartNet (IBM, CDLA-P-2.0) is the approved route to FinTabNet tables. |
| FineVision (HuggingFaceM4, Oct 2025) | Card shows no overall license; paper: "We adhere to source licensing" | per source | Conversion partly done with LLM help (Claude used as an agent for conversion code); Qwen3-32B and Qwen2.5-VL-32B used only to rate turns | Use only individual subsets whose upstream license is verified (as done for SynthChartNet, MapQA, TAT-DQA). Do not use the Qwen-generated rating columns as training text. FineVision's own decontamination is image-only (SSCD, cos >= 0.95) and keeps flagged rows: run ours anyway. |

### 3.1 Eval overlap and decontamination

- **TextVQA val**: TextCaps (shared images), TextVQA train and TextOCR (same Open Images pool), any Open Images-based set. ST-VQA (excluded anyway).
- **ChartQA test**: ChartQA train, ChartGemma, Chart2Text, VisText, any Statista/Pew/OWID/OECD scrape. All are excluded on license; run pHash anyway on all chart data.
- **VQAv2 val / COCO val2017**: any COCO-based set (VQAv2 train, A-OKVQA, TallyQA, VSR, ST-VQA's COCO-Text part, LLaVA). See `sources.md` 4d.
- **MMBench dev**: rows sourced from ScienceQA, web URLs and others (see `docs/eval_sets.md`). Web-scraped sets (LAION-based LLaVAR, Docmatix PDFs) could hold the same images; run pHash.
- **CV-Bench**: built on COCO, ADE20K and Omni3D images. COCO-based training sets need the hash check.
- **DocVQA / InfoVQA**: not evaluated, but IDL/RVL-CDIP and Docmatix (web PDFs) may contain DocVQA pages. Moot if both stay out.

### 3.2 Generated by models with restrictive terms

Exclude under the maintainer's rule: PixMo-Docs and CoSyn-400K (Claude + GPT-4o mini), PixMo-CapQA (Claude), ArxivQA (GPT-4V), LLaVAR (GPT-4), ChartGemma (Gemini Flash-1.5), datikz (GPT-4), MIMIC-CGD (ChatGPT), websight (DeepSeek-Coder terms), Cauldron rendered_text (partly InstructGPT). Qwen: FineVision rating columns. Docmatix uses Phi-3-small (MIT): no model-terms problem; its open question is the PDF images.

### 3.3 Where new document data can come from

With the above excluded, the open, publishable document data is mostly what Cardinal already uses (DocLayNet, PubTabNet, SynthChartNet, TAT-DQA, PlotQA, WTQ/RobuT, our synth_pages). The largest remaining lever is generating more synthetic pages and charts ourselves, with QA written from the generator's ground truth. Docmatix is the one large real-document source; it needs an maintainer decision on web PDFs.

## Sources (accessed 2026-12-03)

- SmolVLM paper, arXiv 2504.05299; HF cards HuggingFaceTB/SmolVLM-500M-Instruct, SmolVLM2-500M-Video-Instruct
- InternVL3 paper, arXiv 2504.10479; InternVL3.5 paper, arXiv 2508.18265; HF cards OpenGVLab/InternVL3-1B, InternVL3_5-1B
- Qwen3.5-0.8B card, huggingface.co/Qwen/Qwen3.5-0.8B
- LFM2.5-VL-450M blog, liquid.ai/blog/lfm2-5-vl-450m (2026-04-08); LFM2-VL-450M card; LFM Open License, liquid.ai/lfm-license
- Granite-Docling-258M card; Granite-4.0-350M-base card
- Florence-2-large card; moondream2 card; moondream.ai/blog/introducing-moondream-0-5b
- Qwen3 technical report, arXiv 2505.09388; Qwen2.5-0.5B, Qwen3-0.6B-Base cards
- Gemma 3 270M card; Gemma 4 Apache-2.0 announcement, opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html
- SmolLM2-360M card
- Docmatix card and blog (huggingface.co/blog/docmatix); pixparse/pdfa-eng-wds card
- allenai/pixmo-docs and allenai/CoSyn-400K cards
- mPLUG/DocStruct4M card; ChartGemma paper, arXiv 2407.04172
- MMInstruction/ArxivQA card; github.com/tingyaohsu/SciCap; SALT-NLP/LLaVAR card
- Donut paper, arXiv 2111.15664 (App. A.2); github.com/clovaai/donut
- aharley/rvl_cdip card; pixparse/idl-wds card
- FineVision paper, arXiv 2510.17269
- Earlier Cauldron license work: `docs/research/sources.md` section 4 (Nov 25)

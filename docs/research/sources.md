# Sources and licenses: research notes

Date: 2026-11-25. Fetched model and dataset cards and small metadata only. No datasets downloaded.
Quotes are copied from the linked pages. Row counts come from the Hugging Face dataset viewer API (`datasets-server.huggingface.co/size`) unless noted.

## 1. Vision encoder

Environment: `transformers==5.24.1`, `torch==2.15.0` (repo uv env).

Both `model.safetensors` files are over 500 MB (SigLIP 2: 1,500,800,904 bytes; SigLIP: 812,672,320 bytes), so I loaded configs from the Hub and ran one forward pass on a randomly initialised vision tower built from each config.

| | google/siglip2-base-patch16-224 | google/siglip-base-patch16-224 |
| --- | --- | --- |
| License (card) | apache-2.0 | apache-2.0 |
| `config.json` model_type | `siglip` (vision: `siglip_vision_model`) | `siglip` |
| Class that loads it | `SiglipModel` / `SiglipVisionModel` | `SiglipModel` / `SiglipVisionModel` |
| Image processor | `SiglipImageProcessor`, 224x224, mean/std 0.5 | same |
| hidden size / MLP | 768 / 3072 | 768 / 3072 |
| layers / heads | 12 / 12 | 12 / 12 |
| patch size / image size | 16 / 224 (196 patches) | 16 / 224 (196 patches) |
| activation, LN eps | gelu_pytorch_tanh, 1e-6 | same |
| position embedding | learned absolute, `nn.Embedding(196, 768)` | same |
| patch embedding | `Conv2d(3, 768, 16, stride 16)` | same |
| pooling head | `SiglipMultiheadAttentionPoolingHead` (learned probe + MHA + LN + MLP) | same |
| vision params | 92.9M | 92.9M |
| text tower | 282M params, Gemma tokenizer, vocab 256,000 | 110M params, vocab 32,000 |
| dummy forward (1x3x224x224) | last_hidden (1, 196, 768), pooler (1, 768) | same |

The patch16-224 SigLIP 2 checkpoint is the FixRes variant. It does not use `Siglip2Model` or the NaFlex path. `transformers` 5.24.1 also has `Siglip2Model` and `Siglip2VisionModel`, but those are for the NaFlex checkpoints.

Source: https://huggingface.co/docs/transformers/main/en/model_doc/siglip2

> "This model is available in two variants:
> - NaFlex supports different resolutions and maintains the native image aspect ratio
> - FixRes supports fixed resolutions and is backwards compatible with SigLIP"

Source: https://huggingface.co/google/siglip2-base-patch16-224 (card header: `license: apache-2.0`; "SigLIP 2 is pre-trained on the WebLI dataset").

The vision tower is a plain pre-LN ViT with learned absolute position embeddings and an attention-pooling head. We can reimplement it in one file and test it for equivalence against `SiglipVisionModel`.

**Recommendation: `google/siglip2-base-patch16-224`.** Its vision tower uses the same class and has the same shapes as SigLIP 1, so the reimplementation and equivalence test are the same work, and the SigLIP 2 paper reports better features for VLM transfer and dense tasks. The cost is a 1.5 GB download and a text tower 2.5x larger (282M vs 110M). This matters only for Cardinal's zero-shot labels on an 8 GB laptop. If that turns out too heavy, SigLIP 1 is a drop-in fallback.

## 2. PixMo-Cap (allenai/pixmo-cap)

Source: https://huggingface.co/datasets/allenai/pixmo-cap

- Collection: "PixMo-Cap was created by recording annotators speaking about an image for 60-90 seconds and then using the [Claude large language model](https://claude.ai/) to turn the audio transcripts(s) into a long caption."
- Fields: "The `transcripts` fields contains one or more audio transcripts" and "The `caption` field contains the caption from the LLM."
- Images: "Images are stored as URLs that will need to be downloaded separately."
- License: "This dataset is licensed by ODC-BY-1.0. It is intended for research and educational use in accordance with Ai2's Responsible Use Guidelines."
- Model terms: "This dataset includes output data generated from Claude which are subject to Anthropic [terms of service](https://www.anthropic.com/legal/commercial-terms) and [usage policy](https://www.anthropic.com/legal/aup)."
- Rows: 717,042 (train).

Verdict: the descriptions come from humans, but the `caption` field was written by Claude (Anthropic) from the transcripts. The card names no model version. The `transcripts` field is human speech converted to text. The card does not say how the audio was transcribed.

Relevant Anthropic terms. Source: https://www.anthropic.com/legal/commercial-terms
- Section D.4 (use restrictions): customer may not "access the Services to build a competing product or service, including to train competing AI models".
- Section B: "Anthropic agrees that Customer (a) retains all rights to its Inputs, and (b) owns its Outputs."

Whether D.4 binds downstream users of a dataset Ai2 released is a legal question for the maintainer. Under the maintainer's rule (skip text from another company's model under restrictive terms), the `caption` field does not qualify for automatic approval. Options for the maintainer:
1. Skip PixMo-Cap.
2. Use only the human `transcripts` field as stage-1 text (raw spoken text, longer and noisier than the captions).
3. Accept the Claude captions.

Status: PENDING, maintainer decides.

## 3. PixMo-CapQA and PixMo-AskModelAnything

PixMo-CapQA. Source: https://huggingface.co/datasets/allenai/pixmo-cap-qa
- "PixMo-CapQA is a synthetic dataset of question/answer pairs about images. The data was generated by using the [Claude](https://www.anthropic.com/claude) large language model to build Q/A pairs from dense captions of images (the model did not see the actual images)."
- "This dataset is licensed under ODC-BY-1.0. ... This dataset includes data generated from Claude which are subject to Anthropic terms of service and usage policy."
- Rows: 271,714. Images: "Images are stored as URLs that will need to be downloaded separately."
- Verdict: **skip**. All of its text is Claude output, which falls under Anthropic's commercial terms (D.4, quoted above).

PixMo-AskModelAnything. Source: https://huggingface.co/datasets/allenai/pixmo-ask-model-anything
- "It contains human-authored question-answer pairs about diverse images with long-form answers."
- "This dataset includes data generated from Claude which are subject to Anthropic terms of service and usage policy."
- Rows: 161,737. Images: "Each row contains an image URL and a Q/A pair."
- The card does not say which part is Claude output. From my reading of the Molmo paper (arXiv 2409.17146), annotators worked with a language-only LLM that drafted answers, which annotators then accepted or rewrote. I did not re-check this.
- Verdict: **skip**. Answers were drafted by Claude, and the card does not let us separate human text from model text.

## 4. The Cauldron (HuggingFaceM4/the_cauldron)

Source: https://huggingface.co/datasets/HuggingFaceM4/the_cauldron

> "Each of the publicly available sub-datasets present in the Cauldron are governed by specific licensing conditions. Therefore, when making use of them you must take into consideration each of the licenses governing each dataset.
> To the extent we have any rights in the prompts, these are licensed under CC-BY-4.0."

> "The Cauldron contains only the train split of each sub-datasets. On top of that, we removed the few examples containing an image also present in the test splits of MMMU, MathVista or MMBench."

Each row is one image (or image set) with one or more Q/A turns. Row counts are Cauldron rows from the dataset viewer. Upstream licenses were read from each source's project page, repo LICENSE file or official card. Three research passes on Nov 25 did this work.

Shared terms used below:
- Open Images (https://storage.googleapis.com/openimages/web/factsfigures_v7.html): "The annotations are licensed by Google LLC under CC BY 4.0 license." "The images are listed as having a CC BY 2.0 license." The page also says Google makes "no representations or warranties regarding the license status of each image".
- COCO: annotations CC BY 4.0. Images follow Flickr terms and carry mixed per-image licenses, including NC and ND (see section 7).

### 4a. Permissive for both text and images (candidates for the maintainer)

| Subset | Rows | Source and license (text / images) | Quote | Stage |
| --- | --- | --- | --- | --- |
| localized_narratives | 199,998 | Localized Narratives, CC BY 4.0 / Open Images, CC BY 2.0 | "All the annotations available through this website are released under a CC BY 4.0 license." (google.github.io/localized-narratives) | 1 (caption) |
| textcaps | 21,953 | TextCaps, CC BY 4.0 / Open Images v3, CC BY 2.0 | "Data is available under CC BY 4.0 license." (textvqa.org/textcaps/dataset) | 1 (caption) |
| textvqa | 21,953 | TextVQA, CC BY 4.0 / Open Images, CC BY 2.0 | "Data is available under CC BY 4.0 license." (textvqa.org/dataset) | 2 (QA) |
| clevr | 70,000 | CLEVR, CC BY 4.0 / synthetic renders, CC BY 4.0 | "All data is released under the Creative Commons CC BY 4.0 license." (cs.stanford.edu/people/jcjohns/clevr) | 2 |
| clevr_math | 70,000 | CLEVR-Math, CC BY-SA 4.0 / synthetic | "Licensed under Creative Commons Attribution Share Alike 4.0 International" (huggingface.co/datasets/dali-does/clevr-math). The metadata says cc-by-4.0, so treat it as BY-SA. | 2 |
| plotqa | 157,070 | PlotQA, CC BY 4.0 / synthetic plots | "All the datasets created as part of this work are released under a CC-BY-4.0 license" (github.com/NiteshMethani/PlotQA) | 2 |
| tat_qa | 2,199 | TAT-QA, CC BY 4.0 / tables rendered from public annual reports | "The TAT-QA dataset is under the license of Creative Commons (CC BY) Attribution 4.0 International" (github.com/NExTplusplus/TAT-QA) | 2 |
| finqa | 5,276 | FinQA, MIT (repo); HF card cc-by-4.0 / rendered tables | repo LICENSE MIT (github.com/czyssrs/FinQA); `license: cc-by-4.0` (huggingface.co/datasets/ibm/finqa) | 2 |
| multihiertt | 7,619 | MultiHiertt, MIT (repo-wide, no separate data license) / rendered tables | repo LICENSE MIT (github.com/psunlpgroup/MultiHiertt) | 2 |
| robut_wtq | 38,246 | RobuT, MIT, over WikiTableQuestions, CC BY-SA 4.0 / rendered Wikipedia tables | WTQ LICENSE "Attribution-ShareAlike 4.0 International" (github.com/ppasupat/WikiTableQuestions); RobuT LICENSE MIT (github.com/yilunzhao/RobuT) | 2 |

Total: 594,314 rows. Stage 1: 221,951 rows (2 subsets). Stage 2: 372,363 rows (8 subsets).

Caveats for the maintainer:
- Open Images lists its images as CC BY 2.0 but does not verify each one. Attribution lists are needed if we publish image bytes.
- BY-SA subsets (clevr_math, robut_wtq) require share-alike on the derived dataset. The trained weights are a separate question.
- RobuT's paper also describes LLM-generated adversarial training data, and the abstract does not name the model. Check that the Cauldron robut_* rows come from the human-annotated perturbations before using them.
- multihiertt and finqa rely on a repo-wide MIT license. No separate data statement exists.
- textvqa train shares the Open Images pool with TextVQA val. TextVQA is not in our eval suite, so there is no conflict.

### 4b. Conditional (permissive text, images or upstream need a decision)

| Subset | Rows | Text license | Issue |
| --- | --- | --- | --- |
| vqav2 | 82,772 | CC BY 4.0 ("licensed under a Commons Attribution 4.0 International License", visualqa.org/terms.html) | COCO train2014 images with mixed Flickr licenses, including NC/ND. The Cauldron drops COCO ids, so the per-image filter needs a sha256 or pHash match back to COCO. Same distribution as our VQAv2 val eval (train2014 vs val2014: no image overlap). |
| aokvqa | 16,539 | Apache-2.0 (github.com/allenai/aokvqa) | COCO **train2017** images. train2017 contains about 35k val2014 images, so some rows likely use VQAv2 **val** eval images. Must decontaminate. Mixed Flickr licenses. |
| tallyqa | 98,680 | Apache-2.0 (github.com/manoja328/TallyQA_dataset) | COCO 2014 (train and val) plus Visual Genome images. May include val2014 images, which overlap the VQAv2 val eval. Mixed Flickr licenses. |
| vsr | 2,157 | Apache-2.0 (github.com/cambridgeltl/visual-spatial-reasoning) | "We use a subset of COCO-2017's train and development images". 294 upstream train rows use **val2017** images, which overlap our COCO val 2017 eval. Exclude, or decontaminate. |
| vqarad | 313 | CC0 1.0 (OSF 89KPS) | MedPix image terms not found. Medical domain, little use for Cardinal. |
| mapqa | 37,417 | CC BY-SA 4.0 ("This work is licensed under a Creative Commons Attribution-ShareAlike 4.0 International License", github.com/OSU-slatelab/MapQA) | The MapQA-U part uses maps scraped from the Kaiser Family Foundation (third-party). |
| robut_wikisql | 74,989 | RobuT MIT; WikiSQL BSD-3-Clause; Wikipedia CC BY-SA | BSD-3 is permissive but outside the maintainer's list. Same LLM-split check as robut_wtq. |
| hitab | 2,500 | C-UDA 1.0 | Weights OK ("does not impose any restriction with respect to the use, modification, or distribution of Results"). Republishing the data requires passing C-UDA on. |

### 4c. Excluded

| Subset | Rows | Reason |
| --- | --- | --- |
| cocoqa | 46,287 | No license stated. COCO 2014 images. |
| visual7w | 14,366 | No data license (MIT covers the toolkit only). COCO images. |
| okvqa | 9,009 | No license stated. COCO 2014 images (test uses val2014, which overlaps the VQAv2 val eval). |
| hateful_memes | 8,500 | Custom Facebook license: no derivative works, no redistribution. Getty images. |
| screen2words | 15,730 | No license on the repo or Rico. App screenshots are third-party content. |
| rendered_text | 10,000 | No license. Font licenses are mixed. Part of the text derives from InstructGPT output (SODA). |
| docvqa | 10,189 | RRC terms unverified. UCSF industry documents. |
| st_vqa | 17,247 | No license found. Mixed sources including ImageNet (non-commercial) and VizWiz. |
| ocrvqa | 165,746 | Amazon book covers, "fair use for academic purposes" only. |
| visualmrc | 3,027 | "SOFTWARE LICENSE AGREEMENT FOR EVALUATION". No distribution. |
| iam | 5,663 | "non-commercial research purpose only". |
| infographic_vqa | 2,118 | No license. Web-scraped infographics. |
| diagram_image_to_text | 300 | No license, no provenance. |
| chart2text | 26,961 | No license. Statista content. |
| dvqa | 200,000 | CC BY-NC 4.0. |
| vistext | 9,969 | GPL-3.0 code license over Statista data. |
| chartqa | 18,265 | GPL-3.0 over charts scraped from Statista, Pew, OWID and OECD. Part of the questions are T5-generated. |
| figureqa | 100,000 | Data license not found (MIT covers code only). Synthetic and low risk: maintainer may revisit. |
| tabmwp | 22,722 | CC BY-NC-SA 4.0. IXL content. |
| robut_sqa | 8,514 | SQA labels conflict (Microsoft Research Data License vs ms-pl). |
| geomverse | 9,303 | No license stated (synthetic). Maintainer may revisit. |
| raven | 42,000 | No data license. GPL-3.0 covers the generator code. |
| intergps | 1,280 | No data license. Textbook scrapes (McGraw-Hill). |
| iconqa | 27,307 | CC BY-NC-SA. IXL: "does not allow the data to be used commercially". |
| ai2d | 2,434 | Annotations CC BY-SA, but the images were scraped from Google Image Search. |
| tqa | 1,493 | CC BY-NC 3.0. |
| scienceqa | 4,976 | CC BY-NC-SA 4.0. IXL content. |
| nlvr2 | 50,426 | Text CC BY 4.0, but "We do not license the NLVR2 images". |
| mimic_cgd | 70,939 | Generated by ChatGPT-0301 (OpenAI terms). CC BY-NC-SA. COCO images. |
| spot_the_diff | 8,566 | VIRAT frames: redistribution only to users who have signed the VIRAT agreement. Images show people. |
| websight | 10,000 | Card is CC BY 4.0, but all of the HTML was generated by Mistral-7B and DeepSeek-Coder-33B (DeepSeek license has use restrictions). Screenshot-to-code is off-task for us. |
| datikz | 47,974 | Mixed per row. Includes GPT-4-generated drawings, which the source paper restricts to non-commercial use. arXiv content. |

### 4d. COCO and eval overlap summary

- COCO val2017 images (our caption eval): VSR (294 train rows). Pairs from MIMIC-CGD may also use them (already excluded).
- val2014 images (our VQAv2 val eval): any subset built on train2017 or on COCO 2014 val. That means A-OKVQA, TallyQA, OK-VQA test (excluded) and Visual Genome-derived rows.
- The decontaminate stage (sha256, pHash and question n-grams) must run on every COCO-derived subset whatever the maintainer decides.

## 5. Multiple-choice benchmark shortlist (eval only, never redistributed)

Eval time assumes letter-logit scoring (one forward pass per question, no generation), 360M LM plus SigLIP base, bf16, batch 64, on one A100. Images and decoding dominate the cost. The estimate is 1 to 3 minutes per set, plus download.

| Benchmark | Size | License | Tests | Images |
| --- | --- | --- | --- | --- |
| A-OKVQA val (MC) | 1,145 | Apache-2.0 | commonsense and world-knowledge VQA, 4 choices | COCO val2017 |
| CV-Bench | 2,638 (2D 1,438, 3D 1,200) | Apache-2.0 | spatial relations, counting, depth order, relative distance | ADE20K val, COCO, Omni3D |
| MMBench dev (EN) | 4,329 rows | Apache-2.0 (repo) | 20 ability dimensions: perception, reasoning, OCR, attributes | "public datasets and Internet" |

Quotes:
- A-OKVQA. https://github.com/allenai/aokvqa shows the "Apache-2.0 license" badge (LICENSE file). Its download script fetches `val2017.zip` from images.cocodataset.org for the val split. HF mirror: https://huggingface.co/datasets/HuggingFaceM4/A-OKVQA (validation 1,145 rows).
- CV-Bench. https://huggingface.co/datasets/nyu-visionx/CV-Bench has `license: apache-2.0`. "By repurposing standard vision benchmarks, `ADE20k`, `COCO` and `OMNI3D`, we assess models at classic vision tasks within a multimodal context." Sample rows show `source_dataset: 'ADE20K Validation Set'`.
- MMBench. https://github.com/open-compass/MMBench shows the "Apache-2.0 license" badge. "MMBench is collected from multiple sources, including public datasets and Internet." Split size is from https://huggingface.co/datasets/lmms-lab/MMBench (`en` dev: 4,329). The license covers the repo. The card states no separate data license, so we use it for eval only.

Alternates:
- ScienceQA-IMG test (about 2k image questions). https://scienceqa.github.io/: "Our dataset is distributed under the CC BY-NC-SA (Attribution-NonCommercial-ShareAlike) license." Non-commercial, which is fine for eval. Note that the Cauldron `scienceqa` train subset is in-distribution.
- AI2D test (3,088, https://huggingface.co/datasets/lmms-lab/ai2d). In-distribution with the Cauldron `ai2d` train subset.

Rejected:
- RealWorldQA (765). `license: cc-by-nd-4.0` (https://huggingface.co/datasets/xai-org/RealworldQA). Usable for eval, but small, and it comes from another company's product.
- BLINK (Apache-2.0). Too hard for a 360M model: scores would sit near chance.
- SEED-Bench (14k). Over the size target.

Notes:
- A-OKVQA val and the COCO part of CV-Bench use COCO val images. These are the same pool as our COCO val 2017 eval, so the decontamination stage already covers them. Add their image hashes and questions to the decontamination set.
- Recommendation: A-OKVQA val. It is the smallest, Apache-2.0, and uses COCO images the model will recognise in distribution. Use CV-Bench as a second set if eval time allows.

## 6. GeoNames cities15000

Source: https://download.geonames.org/export/dump/readme.txt

> "This work is licensed under a Creative Commons Attribution 4.0 License, see https://creativecommons.org/licenses/by/4.0/"

> "cities15000.zip : all cities with a population > 15000 or capitals (ca 25.000), see 'geoname' table for columns"

Status: OK (CC BY 4.0). Attribution is required in the README and the app.

## 7. COCO 2017 image license IDs

Source: the `licenses` header of `annotations/image_info_test-dev2017.json` in http://images.cocodataset.org/annotations/image_info_test2017.zip (1.1 MB). Its `info` block reads "COCO 2017 Dataset", version 1.0, 2017/09/01. The same 8 entries appear in every COCO 2017 annotation file.

| id | name | url | Keep for training/publishing |
| --- | --- | --- | --- |
| 1 | Attribution-NonCommercial-ShareAlike License | http://creativecommons.org/licenses/by-nc-sa/2.0/ | no |
| 2 | Attribution-NonCommercial License | http://creativecommons.org/licenses/by-nc/2.0/ | no |
| 3 | Attribution-NonCommercial-NoDerivs License | http://creativecommons.org/licenses/by-nc-nd/2.0/ | no |
| 4 | Attribution License | http://creativecommons.org/licenses/by/2.0/ | yes |
| 5 | Attribution-ShareAlike License | http://creativecommons.org/licenses/by-sa/2.0/ | yes |
| 6 | Attribution-NoDerivs License | http://creativecommons.org/licenses/by-nd/2.0/ | no |
| 7 | No known copyright restrictions | http://flickr.com/commons/usage/ | yes |
| 8 | United States Government Work | http://www.usa.gov/copyright.shtml | yes |

Keep set for the filter: `{4, 5, 7, 8}`.

COCO terms of use. Source: https://cocodataset.org/#termsofuse (page source: github.com/cocodataset/cocodataset.github.io, `dataset/termsofuse.htm`)

> "The annotations in this dataset along with this website belong to the COCO Consortium and are licensed under a Creative Commons Attribution 4.0 License."
> "The COCO Consortium does not own the copyright of the images. Use of the images must abide by the Flickr Terms of Use."

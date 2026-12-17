Cardinal v0.3.2 is the first public release: a small vision-language model you can run on a laptop and rebuild from this repo.

## What is in it

- **The model.** SigLIP 2 base (512 px tiles) and SmolLM2-360M, joined by a connector trained from zero and fine-tuned in five stages. Weights: [multimodal-ai-engineering/cardinal-vlm](https://huggingface.co/multimodal-ai-engineering/cardinal-vlm) (Apache-2.0).
- **The `cardinal` command** (`pip install cardinal-vlm`, then `cardinal setup`):
  - `cardinal read file.pdf --question "..."` reads PDFs and images; `--chat` keeps the model loaded and streams each answer.
  - `cardinal ask` uses the same model for text-only questions.
  - `cardinal index`, `captions`, `documentary`, `trailer`, `cards` and `serve` turn a folder of your photos into a searchable index and a short film, all on your laptop with no network access.
- **Use with `transformers`.** The Hugging Face repo loads with `AutoModelForCausalLM` and `AutoProcessor` (`trust_remote_code=True`), without the `cardinal` package.
- **Everything needed to rebuild it.** The data pipeline on Lance, every training config, and the run logs behind every reported number.

## Results

The README and the model card compare v0.3.2 with SmolVLM-256M and SmolVLM-500M on ten evals, all run through the same harness. Every run, including earlier versions and the experiments behind each change, is in RESULTS.md.

## Known limits

- English only. One image and one question per call.
- It can misread long digit strings; check exact values.
- On general photo questions it trails SmolVLM-256M.

Commit ids in the run logs refer to the development history, which is not part of this repo.

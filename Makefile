SAMPLE ?= 2000
CONFIG ?= configs/pipeline.yaml
PY = uv run python

COCO_ZIP = data/coco/annotations_trainval2017.zip
COCO_ANN = data/coco/annotations/captions_train2017.json

.PHONY: results pipeline ingest validate dedup decontaminate score select pack load \
	coco models bench stats clean-versions test test-real track-a-data track-a-train track-a-eval

# All eight stages, then drop untagged Lance versions left by earlier runs.
pipeline: coco models ingest validate dedup decontaminate score select pack load clean-versions

# Annotations only (241 MB). Images are fetched one by one for the sample.
$(COCO_ANN):
	mkdir -p data/coco
	curl -sSfL -o $(COCO_ZIP) http://images.cocodataset.org/annotations/annotations_trainval2017.zip
	cd data/coco && unzip -o -q annotations_trainval2017.zip 'annotations/captions_*'

coco: $(COCO_ANN)
	$(PY) -m pipeline.coco --config $(CONFIG) --counts docs/research/coco_license_counts.md

# SigLIP2 weights, the SmolLM2 tokenizer and SmolLM2-360M/135M weights at
# pinned revisions. Everything else loads them with local_files_only, so this
# is the only step that downloads them.
models:
	$(PY) -m pipeline.models
	$(PY) -m model.loaders

ingest:
	$(PY) -m pipeline.ingest --config $(CONFIG) --coco-sample $(SAMPLE)

validate:
	$(PY) -m pipeline.validate --config $(CONFIG)

dedup:
	$(PY) -m pipeline.dedup --config $(CONFIG)

decontaminate:
	$(PY) -m pipeline.decontaminate --config $(CONFIG)

score:
	$(PY) -m pipeline.score --config $(CONFIG)

select:
	$(PY) -m pipeline.select --config $(CONFIG)

pack:
	$(PY) -m pipeline.pack --config $(CONFIG)

load:
	$(PY) -m pipeline.load --config $(CONFIG)

bench:
	$(PY) scripts/bench_load.py --config $(CONFIG)

stats:
	$(PY) -m pipeline.report --config $(CONFIG) --out docs/data_report.md

clean-versions:
	$(PY) -c "from pipeline.common import load_config; from pipeline.lance_io import drop_untagged_versions as d; c = load_config('$(CONFIG)'); d(c['dataset_uri']); d(c['images_uri']); d(c['pack']['packed_uri'])"

test:
	uv run pytest -q

# Our modules vs. transformers on the real weights. Needs `make models`.
test-real:
	uv run pytest -q -m real

# Track A: 50k synthetic scenes through stages 1-8, train from scratch, eval.
# RUN is the run folder for eval, e.g. make track-a-eval RUN=runs/track_a-...
track-a-data:
	$(PY) -m track_a.data --config configs/track_a.yaml

track-a-train:
	$(PY) -m train.train --config configs/track_a.yaml

track-a-eval:
	$(PY) -m eval.track_a_eval --run $(RUN)

# README and RESULTS tables from runs/*.jsonl.
results:
	$(PY) scripts/results.py

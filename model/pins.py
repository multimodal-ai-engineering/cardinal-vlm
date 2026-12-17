"""Pinned Hugging Face repos shared by the pipeline (pipeline/models.py) and the
model loaders (model/loaders.py).

They live on the model side so model/ imports nothing from pipeline/: the wheel
ships model/ inside Cardinal and leaves pipeline/ out. No imports here.

Revisions are commit hashes from the Hub API (checked 2026-11-25; SIGLIP_512
2026-12-03). A moved
`main` branch cannot change our results.
"""

SIGLIP = {
    # Model card says model_type "siglip" (the FixRes SigLIP2 variant), so it
    # loads with SiglipModel. Docs: huggingface.co/docs/transformers/model_doc/siglip2
    "repo_id": "google/siglip2-base-patch16-224",
    "revision": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
    "allow_patterns": [
        "config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
    ],
}

SIGLIP_512 = {
    # v0.3 high-res encoder. Same ViT as the 224 one (config.json: model_type
    # "siglip", vision_config.image_size 512), so model/vision.py loads it with
    # the same name table. Its position table is (1024, 768): one learned vector
    # per cell of the 32 x 32 patch grid, so no interpolation is needed.
    # License apache-2.0 (model card). Revision from the Hub API, 2026-12-03.
    # Not the NaFlex variant (google/siglip2-base-patch16-naflex, also
    # apache-2.0): NaFlex keeps each image's aspect ratio with a variable number
    # of patches, resizes its position table per image and needs padding masks
    # in attention (model_type "siglip2", a different module). model/tiling.py
    # already handles size and aspect ratio with fixed square views, so the
    # fixed-resolution 512 checkpoint fits model/vision.py unchanged, every view
    # costs the same, and views batch without masks.
    "repo_id": "google/siglip2-base-patch16-512",
    "revision": "a89f5c5093f902bf39d3cd4d81d2c09867f0724b",
    "allow_patterns": SIGLIP["allow_patterns"],
}

# The vision tower to load for each view size (model/loaders.py:pretrained_vision).
SIGLIP_BY_IMAGE_SIZE = {224: SIGLIP, 512: SIGLIP_512}

SMOLLM2_TOKENIZER = {
    # Tokenizer files only; the LM weights are fetched later by model/ code.
    "repo_id": "HuggingFaceTB/SmolLM2-360M",
    "revision": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
    "allow_patterns": [
        "config.json",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    ],
}

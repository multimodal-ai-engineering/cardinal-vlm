"""Hugging Face config for a Cardinal Track B checkpoint.

This file is copied into an exported model folder by scripts/export_hf.py and
loaded with `trust_remote_code=True`. It must not import `cardinal` or `model`.

The fields mirror the `model` block of a Cardinal checkpoint config:

    vision           VisionConfig fields (model/vision.py), e.g. image_size 512
    pixel_shuffle    connector scale (model/connector.py), 4 for v0.3
    vocab_size ...   LMConfig fields (model/lm.py) under the names Hugging Face
                     uses for Llama, so that generic tools (the KV cache,
                     device maps) find the number of layers and heads
    image_token_id   the placeholder id in input_ids, -200 (model/vlm.py)

Configs in transformers 5.x are dataclasses: fields are class annotations
with defaults, and `__post_init__` replaces `__init__`
(transformers/models/llama/configuration_llama.py, 5.24.1).
"""

from transformers import PreTrainedConfig


class CardinalConfig(PreTrainedConfig):
    model_type = "cardinal_vlm"

    # Vision encoder: VisionConfig fields. None means SigLIP 2 base patch16-512.
    vision: dict | None = None
    pixel_shuffle: int = 4

    # Language model: SmolLM2-360M defaults (model/lm.py:SMOLLM2_360M).
    vocab_size: int = 49152
    hidden_size: int = 960
    num_hidden_layers: int = 32
    num_attention_heads: int = 15
    num_key_value_heads: int = 5
    intermediate_size: int = 2560
    rms_norm_eps: float = 1e-5
    rope_theta: float = 100000.0
    # SmolLM2's context length. Prompt plus answer must fit in it.
    max_position_embeddings: int = 8192

    image_token_id: int = -200
    # The output head reuses the embedding matrix directly (model/lm.py), so
    # there is no separate lm_head weight for transformers to tie.
    tie_word_embeddings: bool = False
    use_cache: bool = True

    def __post_init__(self, **kwargs):
        if self.vision is None:
            self.vision = {"image_size": 512, "patch_size": 16}
        super().__post_init__(**kwargs)

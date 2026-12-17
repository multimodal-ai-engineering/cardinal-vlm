"""Hugging Face wrapper for the Cardinal Track B model. Read top to bottom.

This file is copied into an exported model folder by scripts/export_hf.py,
next to copies of the repo's model files (attention.py, vision.py,
connector.py, lm.py, vlm.py, tiling.py). It imports them with relative
imports, so the folder works with `trust_remote_code=True` and without the
`cardinal` package.

    input_ids (1, T)          text ids, with -200 where image vectors go
    pixel_values (V, 3, S, S) the views of one image (CardinalProcessor)
      -> VisionEncoder + Connector         (V, K, D) image vectors
      -> embed text, splice image vectors  (1, T, D)
      -> LM blocks with a KV cache         (1, T, D)
      -> final RMSNorm, tied head          logits (1, T or 1, vocab)

The weights keep the names of a Cardinal checkpoint (vision.*, connector.*,
lm.*), so export writes the state dict as it is.

`generate()` works with transformers' DynamicCache: each layer's keys and
values go into the cache before the grouped-query repeat, and a new token
attends to every cached position. The steps match cardinal/doc_model.py
(cached_forward), which is what tests/test_hf_export.py compares against.

Limits: one image and one prompt per call (batch size 1, no padding).
Different images have different numbers of views, so a batch would need
padding and a padding-aware mask, which this wrapper does not implement.
"""

import torch
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .attention import merge_heads, split_heads
from .configuration_cardinal import CardinalConfig
from .connector import Connector
from .lm import LanguageModel, LMConfig, apply_rope, repeat_kv, rope_cos_sin
from .vision import VisionConfig, VisionEncoder
from .vlm import splice_images


def lm_config(config: CardinalConfig) -> LMConfig:
    """The repo's LMConfig from the Hugging Face field names."""
    return LMConfig(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        num_layers=config.num_hidden_layers,
        num_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads,
        mlp_size=config.intermediate_size,
        rms_norm_eps=config.rms_norm_eps,
        rope_theta=config.rope_theta,
    )


def allowed_positions(T: int, past: int, device) -> torch.Tensor | None:
    """Attention mask for T new tokens after `past` cached ones; True = may attend.

    None means "no mask needed": a single new token may see the whole cache.
    The prefill (past 0) uses SDPA's is_causal instead, see `attend`.
    """
    if T == 1:
        return None
    rows = torch.arange(past, past + T, device=device)[:, None]
    cols = torch.arange(past + T, device=device)[None, :]
    return cols <= rows  # (T, past + T)


def attend(q, k, v, past: int) -> torch.Tensor:
    """Causal attention of q (new positions) over k, v (cached plus new)."""
    T = q.shape[2]
    if past == 0:
        return nn.functional.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
    mask = allowed_positions(T, past, q.device)
    return nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class CardinalForConditionalGeneration(PreTrainedModel, GenerationMixin):
    config_class = CardinalConfig
    main_input_name = "input_ids"
    # Blocks that must stay on one device if someone uses device_map="auto".
    _no_split_modules = ("VisionBlock", "DecoderBlock")

    def __init__(self, config: CardinalConfig):
        super().__init__(config)
        vision_cfg = VisionConfig(**config.vision)
        self.vision = VisionEncoder(vision_cfg)
        self.connector = Connector(vision_cfg.hidden_size, config.hidden_size, config.pixel_shuffle)
        self.lm = LanguageModel(lm_config(config))
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.lm.embed

    # -- inputs ------------------------------------------------------------

    def embed_inputs(self, input_ids, pixel_values) -> torch.Tensor:
        """(1, T) ids and (V, 3, S, S) pixels -> (1, T, D) input embeddings."""
        is_image = input_ids == self.config.image_token_id
        # Placeholders get a dummy id for the lookup; splice overwrites them.
        embeds = self.lm.embed(input_ids.masked_fill(is_image, 0))
        if pixel_values is None or not is_image.any():
            return embeds
        pixels = pixel_values.to(device=embeds.device, dtype=self.vision.embed.proj.weight.dtype)
        features = self.vision(pixels, use_sdpa=True)  # (V, patches, 768)
        return splice_images(
            embeds, input_ids, self.connector(features), self.config.image_token_id
        )

    # -- the language model with a cache ----------------------------------

    def run_lm(self, x, cache) -> torch.Tensor:
        """The LM blocks on new positions; keys and values go into `cache`.

        Same steps as model/lm.py (DecoderBlock, LMAttention). Without a cache
        every call is a full forward from position 0.
        """
        lm, cfg = self.lm, self.lm.cfg
        past = cache.get_seq_length() if cache is not None else 0
        positions = torch.arange(past, past + x.shape[1], device=x.device)[None]
        cos, sin = rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        n_rep = cfg.num_heads // cfg.num_kv_heads
        for i, block in enumerate(lm.blocks):
            attn, h = block.attn, block.norm1(x)
            q = split_heads(attn.q(h), cfg.num_heads)
            k = split_heads(attn.k(h), cfg.num_kv_heads)
            v = split_heads(attn.v(h), cfg.num_kv_heads)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            if cache is not None:
                # Cached before repeat_kv: grouped-query attention keeps the cache 3x smaller.
                k, v = cache.update(k, v, i)
            out = attend(q, repeat_kv(k, n_rep), repeat_kv(v, n_rep), past)
            x = x + attn.out(merge_heads(out))
            x = x + block.mlp(block.norm2(x))
        return lm.final_norm(x)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        cache: DynamicCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int = 0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        """Logits for the new positions, and the updated cache when use_cache.

        logits_to_keep = N > 0 scores only the last N positions; generate()
        passes 1, since only the last position picks the next token.
        """
        if attention_mask is not None and not bool(attention_mask.all()):
            raise NotImplementedError("padding is not supported: pass one image and one prompt")
        if inputs_embeds is None:
            inputs_embeds = self.embed_inputs(input_ids, pixel_values)
        if inputs_embeds.shape[0] != 1:
            raise NotImplementedError("batch size 1 only: pass one image and one prompt")
        if use_cache is None:
            use_cache = self.config.use_cache
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if not use_cache:
            cache = None
        hidden = self.run_lm(inputs_embeds, cache)
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        logits = hidden @ self.lm.embed.weight.T  # tied head
        return CausalLMOutputWithPast(logits=logits, cache=cache)

    # -- a plain helper ----------------------------------------------------

    @torch.inference_mode()
    def answer(self, image, question: str, processor, max_new_tokens: int = 64, tile=None) -> str:
        """Greedy answer to one question about one PIL image, as `cardinal read` does.

        tile: None uses the processor's default (tile documents and charts);
        False gives one view, which is how photos were trained.
        """
        inputs = processor(images=image, text=question, tile=tile, return_tensors="pt")
        inputs = inputs.to(self.device)
        out = self.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1] :]
        return processor.decode(new, skip_special_tokens=True).strip()

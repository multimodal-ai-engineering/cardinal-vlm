"""The vision-language model: vision -> connector -> splice -> LM. Read top to bottom.

    images (N, 3, 224, 224)          N images in the batch, in row order
      -> VisionEncoder               (N, 196, 768)
      -> Connector                   (N, 49, 960)
    input_ids (B, T)                 each image appears as 49 placeholder ids

(Shapes for v0.2. v0.3 uses 512 px views, 1024 patches and a 4 x 4 pixel
shuffle: (N, 3, 512, 512) -> (N, 1024, 768) -> (N, 64, D). Every size comes
from the configs, so the code below never names a number.)
      -> embed text tokens           (B, T, 960)
      -> splice                      placeholders replaced by the 49 image vectors
      -> LanguageModel               logits (B, T, vocab)
      -> masked next-token loss      only answer tokens count

Stage 3 (model/tiling.py): one image may be several views (tiles plus a
global view), and a row may hold no image at all. Every view of every image in
the batch goes through the encoder in one call, so N counts views, not images;
splice fills them in reading order, which is the order pack.py wrote them.

The placeholder id is -200 (pipeline/pack.py, as in LLaVA). It is negative on
purpose: it is not a real vocabulary entry, so an embedding lookup on it would
fail loudly instead of silently using some token's vector.
"""

import torch
from torch import nn

from .connector import Connector
from .lm import LanguageModel, LMConfig
from .vision import VisionConfig, VisionEncoder

IMAGE_TOKEN_ID = -200


def image_tokens(vision_cfg: VisionConfig, connector_scale: int) -> int:
    """Tokens per view: patches / scale^2. 196 / 4 = 49 (v0.2), 1024 / 16 = 64 (v0.3)."""
    return vision_cfg.num_patches // connector_scale**2


def set_trainable(module: nn.Module, trainable: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(trainable)


def splice_images(text_embeds, input_ids, image_embeds, image_token_id=IMAGE_TOKEN_ID):
    """Write image vectors into the placeholder positions of the text embeddings.

    text_embeds (B, T, D), input_ids (B, T), image_embeds (N, K, D), K = 49 or 64.
    Placeholders are filled in reading order: row 0 left to right, then row 1, ...
    so the n-th image of the batch must be the n-th run of K placeholders.
    A packed row may hold several images; this order handles that.
    """
    is_image = input_ids == image_token_id  # (B, T)
    flat = image_embeds.reshape(-1, image_embeds.shape[-1])  # (N * 49, D)
    assert int(is_image.sum()) == flat.shape[0], (
        f"{int(is_image.sum())} placeholders but {flat.shape[0]} image vectors"
    )
    out = text_embeds.clone()
    out[is_image] = flat.to(out.dtype)  # boolean indexing walks (B, T) in reading order
    return out


def masked_next_token_loss(logits, input_ids, loss_mask):
    """Mean cross-entropy over answer tokens only.

    Position t predicts token t + 1, so logits drop the last position and
    targets drop the first. loss_mask (B, T) marks which *targets* count: 1 on
    answer tokens and the final <eos>, 0 on image placeholders, prompts and
    padding. Dividing by the number of answer tokens (not by T) keeps the loss
    scale independent of how long the prompt was.
    """
    logits = logits[:, :-1]  # (B, T-1, V): predictions for tokens 1..T-1
    targets = input_ids[:, 1:]  # (B, T-1)
    weights = loss_mask[:, 1:].to(logits.dtype)  # (B, T-1)
    # Placeholders (-200) are never targets with weight 1, but cross_entropy
    # still needs a valid class index, so replace them with 0 before the lookup.
    safe_targets = targets.clamp(min=0)
    per_token = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), safe_targets.reshape(-1), reduction="none"
    ).reshape(targets.shape)
    return (per_token * weights).sum() / weights.sum().clamp(min=1)


class VLM(nn.Module):
    def __init__(
        self,
        vision_cfg: VisionConfig,
        lm_cfg: LMConfig,
        train_vision: bool = False,
        train_connector: bool = True,
        train_lm: bool = False,
        connector_scale: int = 2,
        vision_top_layers: int = 0,
    ):
        """connector_scale is the pixel-shuffle factor: 2 for Track B v0.2 (196 ->
        49 tokens), 4 for v0.3 (1024 -> 64), 1 for Track A, whose 64 patches are
        already few. vision_top_layers: see `freeze`."""
        super().__init__()
        self.vision = VisionEncoder(vision_cfg)
        self.connector = Connector(vision_cfg.hidden_size, lm_cfg.hidden_size, connector_scale)
        self.lm = LanguageModel(lm_cfg)
        self.image_tokens = image_tokens(vision_cfg, connector_scale)
        self.freeze(train_vision, train_connector, train_lm, vision_top_layers)

    def freeze(
        self,
        train_vision: bool,
        train_connector: bool,
        train_lm: bool,
        vision_top_layers: int = 0,
    ) -> None:
        """Choose which parts learn. Stage 1 alignment trains the connector only,
        so the pretrained vision and language weights are not disturbed while the
        connector is still random.

        vision_top_layers = N > 0 (with train_vision False) unfreezes only the
        last N encoder blocks and the final LayerNorm. Why the top ones: the
        lower blocks compute generic edges and strokes that 512 px pages share
        with SigLIP's pretraining photos; the top blocks decide which features
        reach the connector, which is where small printed text is lost. The
        frozen lower blocks also keep no activations for backward (their inputs
        and weights need no gradient), so the memory cost is N blocks, not 12.
        """
        set_trainable(self.vision, train_vision)
        if vision_top_layers and not train_vision:
            assert vision_top_layers <= len(self.vision.blocks), "more layers than the encoder has"
            for block in self.vision.blocks[-vision_top_layers:]:
                set_trainable(block, True)
            set_trainable(self.vision.post_norm, True)
        set_trainable(self.connector, train_connector)
        set_trainable(self.lm, train_lm)

    def embed_images(self, images: torch.Tensor, use_sdpa: bool = False) -> torch.Tensor:
        """(N, 3, S, S) views -> (N, image_tokens, D). N may be 0 (a text-only batch)."""
        if images.shape[0] == 0:
            return images.new_zeros(0, self.image_tokens, self.connector.fc2.out_features)
        # All views in one call. With the encoder frozen, neither its weights nor
        # the pixels need gradients, so autograd keeps none of its activations:
        # many views cost encoder compute, not training memory. With the top
        # blocks unfrozen (`freeze`), only those blocks keep activations.
        features = self.vision(images, use_sdpa)  # (N, 196, 768) at 224, (N, 1024, 768) at 512
        return self.connector(features)  # (N, 49, D) or (N, 64, D)

    def forward(
        self, input_ids, images, loss_mask=None, mask=None, position_ids=None, use_sdpa=False
    ):
        """Returns (logits, loss). loss is None when no loss_mask is given."""
        image_embeds = self.embed_images(images, use_sdpa)
        # Placeholders get a dummy id for the lookup; splice overwrites them.
        text_ids = input_ids.masked_fill(input_ids == IMAGE_TOKEN_ID, 0)
        text_embeds = self.lm.embed(text_ids)  # (B, T, 960)
        inputs_embeds = splice_images(text_embeds, input_ids, image_embeds)
        logits = self.lm(
            inputs_embeds=inputs_embeds, mask=mask, position_ids=position_ids, use_sdpa=use_sdpa
        )
        loss = None if loss_mask is None else masked_next_token_loss(logits, input_ids, loss_mask)
        return logits, loss

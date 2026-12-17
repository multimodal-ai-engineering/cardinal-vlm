"""Hugging Face processor for Cardinal Track B: image views, prompt and tokens.

This file is copied into an exported model folder by scripts/export_hf.py,
next to tiling.py (the repo's model/tiling.py). Read top to bottom.

    image (PIL), question (str)
      -> grid_for           (rows, cols) from the image size and the training rule
      -> cut_views          tiles row by row, then one global view, each S x S
      -> pixels             (V, 3, S, S) in [-1, 1]
      -> token ids          [image part] Question: <question>\\nAnswer:

The image part is the tile markers as plain text plus K = -200 placeholders
per view (tiling.image_token_ids). The model swaps the placeholders for image
vectors. No <bos>: training rows have none (pipeline/pack.py). The answer
ends at a newline or <eos>; generation_config.json lists both as stop ids.

Tiling. Training tiled documents, charts and tables (up to 9 tiles of 512 px
plus a global view) and gave photos one view. `tile=True` (the default) is
right for documents; pass `tile=False` for photos.

There is no separate image processor class: the pixel step is a resize and
a rescale, and the token layout depends on the grid it picks, so both live
in this one class. All settings come from processor_config.json.
"""

import numpy as np
from PIL import Image
from transformers import BatchFeature
from transformers.processing_utils import ProcessorMixin

from .tiling import cut_views, grid_for, image_token_ids


class CardinalProcessor(ProcessorMixin):
    def __init__(
        self,
        tokenizer=None,
        image_size: int = 512,
        image_tokens: int = 64,
        image_token_id: int = -200,
        tiling: dict | None = None,
        tile: bool = True,
        chat_template=None,
        **kwargs,
    ):
        """image_size: pixels per view side. image_tokens: placeholders per view.
        tiling: the checkpoint's `pack.tiling` block, or None for one view always.
        tile: the default for calls that do not say."""
        self.image_size = image_size
        self.image_tokens = image_tokens
        self.image_token_id = image_token_id
        self.tiling = tiling
        self.tile = tile
        super().__init__(tokenizer, chat_template=chat_template)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def image_part(self, image: Image.Image, tile: bool) -> tuple[list[int], np.ndarray]:
        """(ids, pixels) for one image: markers and placeholders, (V, 3, S, S) in [-1, 1]."""
        grid = (1, 1)
        if self.tiling and tile:
            grid = grid_for(image.width, image.height, self.tiling)
        ids, _ = image_token_ids(grid, self.encode, self.image_tokens, self.image_token_id)
        views = cut_views(image, grid, self.image_size)
        pixels = np.stack([np.asarray(v, dtype=np.uint8) for v in views])  # (V, S, S, 3)
        pixels = pixels.transpose(0, 3, 1, 2).astype(np.float32)
        # The scaling training used (train.to_model_inputs): 0..255 -> -1..1.
        return ids, pixels / 127.5 - 1.0

    def __call__(
        self, images=None, text=None, tile: bool | None = None, return_tensors=None, **kwargs
    ):
        """One image (or None) and one question -> input_ids, attention_mask, pixel_values.

        `text` is the question only; the prompt format is added here.
        A list of one image or one question is accepted too.
        """
        image = one(images, "image")
        question = one(text, "question")
        if question is None:
            raise ValueError("pass text=<question>")
        tile = self.tile if tile is None else tile
        data = {}
        ids = []
        if image is not None:
            if not isinstance(image, Image.Image):
                image = Image.fromarray(np.asarray(image))
            ids, data["pixel_values"] = self.image_part(image, tile)
        ids = ids + self.encode(f"Question: {question}\nAnswer:")
        data["input_ids"] = [ids]
        data["attention_mask"] = [[1] * len(ids)]
        return BatchFeature(data, tensor_type=return_tensors)

    def decode(self, ids, **kwargs) -> str:
        """Token ids -> text. Image placeholders (negative ids) are dropped."""
        ids = [int(i) for i in ids if int(i) >= 0]
        return self.tokenizer.decode(ids, **kwargs)

    def batch_decode(self, sequences, **kwargs) -> list[str]:
        return [self.decode(ids, **kwargs) for ids in sequences]

    @property
    def model_input_names(self) -> list[str]:
        return ["input_ids", "attention_mask", "pixel_values"]


def one(value, name: str):
    """The single item of `value`, which may be the item itself or a list of one."""
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise NotImplementedError(f"one {name} per call: got {len(value)}")
        return value[0]
    return value

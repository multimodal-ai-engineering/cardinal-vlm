"""SigLIP image and text embeddings, loaded only from the local model folder.

The indexer needs two things from SigLIP: an image embedding per item (for search and
themes later) and zero-shot label scores (to flag screenshots and documents). Both come
from the same normalized embeddings, so each image goes through the model once.
"""

from pathlib import Path

import numpy as np

# Labels for the screenshot/document check. The first one is the "keep" label.
ZERO_SHOT_LABELS = {
    "photo": "a photo",
    "screenshot": "a screenshot of a phone",
    "receipt": "a receipt",
    "document": "a document",
    "id_card": "an ID card",
}


class SiglipEmbedder:
    def __init__(self, model, image_processor, tokenizer, device: str = "cpu"):
        self.model = model.eval().to(device)
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.device = device
        self.dim = model.config.vision_config.hidden_size
        # SigLIP scores a pair as sigmoid(scale * cos + bias); we keep both to rank labels.
        self.logit_scale = float(model.logit_scale.exp().item())
        self.logit_bias = float(model.logit_bias.item())

    def embed_images(self, images: list) -> np.ndarray:
        import torch

        pixels = self.image_processor(images=images, return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            out = self.model.get_image_features(pixel_values=pixels.to(self.device))
        return _normalize(_pooled(out))

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        import torch

        # SigLIP was trained with max_length padding; other padding changes the scores.
        tokens = self.tokenizer(texts, padding="max_length", return_tensors="pt")
        with torch.inference_mode():
            out = self.model.get_text_features(input_ids=tokens["input_ids"].to(self.device))
        return _normalize(_pooled(out))


def _pooled(out) -> np.ndarray:
    tensor = out.pooler_output if hasattr(out, "pooler_output") else out
    return tensor.float().cpu().numpy()


def _normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


def zero_shot(image_emb: np.ndarray, label_emb: np.ndarray, scale: float, bias: float):
    """Softmax over labels of the SigLIP logits. Returns (n_images, n_labels)."""
    logits = scale * image_emb @ label_emb.T + bias
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True)


def pick_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_siglip(model_dir: Path, device: str | None = None) -> SiglipEmbedder:
    """Load SigLIP from a local folder. Never downloads."""
    from transformers import AutoImageProcessor, AutoTokenizer, SiglipModel

    model = SiglipModel.from_pretrained(model_dir, local_files_only=True)
    image_processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    return SiglipEmbedder(model, image_processor, tokenizer, device or pick_device())

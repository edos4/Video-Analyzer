"""Image embedding encoders: SigLIP2 (default), CLIP (fallback)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from PIL import Image


class ImageEncoder(ABC):
    @abstractmethod
    def encode(self, images: list[np.ndarray]) -> np.ndarray:
        """Encode a list of RGB HWC uint8 images → (N, D) float32 embeddings."""

    def encode_text(self, texts: list[str]) -> np.ndarray:
        """Encode text into the same space as images, for text→image search."""
        raise NotImplementedError(f"{type(self).__name__} does not support text encoding")


class SigLIP2Encoder(ImageEncoder):
    """google/siglip2-base-patch16-224 — good balance of quality and size."""

    MODEL_ID = "google/siglip2-base-patch16-224"

    def __init__(self, device: str | None = None):
        self._device = device
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, AutoModel
        from video_analyzer.utils import get_device

        device = self._device or get_device()
        self._processor = AutoProcessor.from_pretrained(self.MODEL_ID)
        self._model = AutoModel.from_pretrained(
            self.MODEL_ID,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        ).to(device)
        self._model.eval()
        self._device = device

    def encode(self, images: list[np.ndarray]) -> np.ndarray:
        self._load()
        import torch

        pils = [Image.fromarray(img) for img in images]
        inputs = self._processor(images=pils, return_tensors="pt", padding=True).to(self._device)
        with torch.no_grad():
            feats = self._model.get_image_features(**inputs)
        return feats.cpu().float().numpy()

    def encode_text(self, texts: list[str]) -> np.ndarray:
        self._load()
        import torch

        inputs = self._processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self._device)
        with torch.no_grad():
            feats = self._model.get_text_features(**inputs)
        return feats.cpu().float().numpy()


class CLIPEncoder(ImageEncoder):
    """openai/clip-vit-base-patch32 — smaller, widely supported fallback."""

    MODEL_ID = "openai/clip-vit-base-patch32"

    def __init__(self, device: str | None = None):
        self._device = device
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import CLIPProcessor, CLIPModel
        from video_analyzer.utils import get_device

        device = self._device or get_device()
        self._processor = CLIPProcessor.from_pretrained(self.MODEL_ID)
        self._model = CLIPModel.from_pretrained(
            self.MODEL_ID,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        ).to(device)
        self._model.eval()
        self._device = device

    def encode(self, images: list[np.ndarray]) -> np.ndarray:
        self._load()
        import torch

        pils = [Image.fromarray(img) for img in images]
        inputs = self._processor(images=pils, return_tensors="pt", padding=True).to(self._device)
        with torch.no_grad():
            feats = self._model.get_image_features(**inputs)
        return feats.cpu().float().numpy()

    def encode_text(self, texts: list[str]) -> np.ndarray:
        self._load()
        import torch

        inputs = self._processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self._device)
        with torch.no_grad():
            feats = self._model.get_text_features(**inputs)
        return feats.cpu().float().numpy()


def build_image_encoder(config: "Config") -> ImageEncoder:  # noqa: F821
    enc = config.embeddings.image_encoder
    if enc == "siglip2":
        return SigLIP2Encoder()
    if enc == "clip":
        return CLIPEncoder()
    raise ValueError(f"Unknown image encoder: {enc}")

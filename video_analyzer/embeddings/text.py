"""Text embedding encoders: BGE-M3 (default), sentence-transformers (fallback)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class TextEncoder(ABC):
    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of strings → (N, D) float32 embeddings."""


class BGEM3Encoder(TextEncoder):
    """BAAI/bge-m3 — 100+ languages, 8192 token context."""

    MODEL_ID = "BAAI/bge-m3"

    def __init__(self, device: str | None = None):
        self._device = device
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from FlagEmbedding import BGEM3FlagModel
        from video_analyzer.utils import get_device

        device = self._device or get_device()
        use_fp16 = device != "cpu"
        self._model = BGEM3FlagModel(self.MODEL_ID, use_fp16=use_fp16)

    def encode(self, texts: list[str]) -> np.ndarray:
        self._load()
        result = self._model.encode(texts, return_dense=True)
        return result["dense_vecs"].astype(np.float32)


class SentenceTransformerEncoder(TextEncoder):
    """all-MiniLM-L6-v2 — lightweight fallback."""

    MODEL_ID = "all-MiniLM-L6-v2"

    def __init__(self, device: str | None = None):
        self._device = device
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer
        from video_analyzer.utils import get_device

        device = self._device or get_device()
        self._model = SentenceTransformer(self.MODEL_ID, device=device)

    def encode(self, texts: list[str]) -> np.ndarray:
        self._load()
        return self._model.encode(texts, convert_to_numpy=True).astype(np.float32)


def build_text_encoder(config: "Config") -> TextEncoder:  # noqa: F821
    enc = config.embeddings.text_encoder
    if enc == "bge-m3":
        return BGEM3Encoder()
    if enc == "sentence-transformers":
        return SentenceTransformerEncoder()
    raise ValueError(f"Unknown text encoder: {enc}")

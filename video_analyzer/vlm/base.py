"""Abstract VLM base class."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class VLM(ABC):
    @abstractmethod
    def describe(self, image: np.ndarray) -> str:
        """Generate a text description of an RGB image (HWC uint8)."""

    def describe_batch(self, images: list[np.ndarray]) -> list[str]:
        """Describe a batch of images. Default: call describe() sequentially."""
        return [self.describe(img) for img in images]


def build_vlm(config: "Config") -> VLM:  # noqa: F821
    from video_analyzer.config import Config
    cfg = config.vlm
    if cfg.backend == "openai_compat":
        from video_analyzer.vlm.openai_compat_vlm import OpenAICompatVLM
        return OpenAICompatVLM(model=cfg.model, base_url=cfg.base_url, concurrency=cfg.concurrency)
    if cfg.backend == "anthropic":
        from video_analyzer.vlm.anthropic_vlm import AnthropicVLM
        return AnthropicVLM(model=cfg.model)
    if cfg.backend == "transformers":
        from video_analyzer.vlm.transformers_vlm import TransformersVLM
        return TransformersVLM(model_id=cfg.model)
    raise ValueError(f"Unknown VLM backend: {cfg.backend}")

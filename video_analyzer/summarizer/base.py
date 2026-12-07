"""Abstract LLM base class (text and optional vision)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class LLM(ABC):
    supports_vision: bool = False

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Send a text prompt and return the completion."""

    def complete_with_images(self, prompt: str, images: list[np.ndarray]) -> str:
        """Send a prompt with images. Only valid when supports_vision=True."""
        raise NotImplementedError(f"{type(self).__name__} does not support vision")


# Backwards-compatible alias
TextLLM = LLM


def build_llm(config: "Config") -> LLM:  # noqa: F821
    cfg = config.summarizer
    if cfg.backend == "anthropic":
        from video_analyzer.summarizer.anthropic_llm import AnthropicLLM
        return AnthropicLLM(model=cfg.model)
    if cfg.backend == "openai_compat":
        from video_analyzer.summarizer.openai_compat_llm import OpenAICompatLLM
        return OpenAICompatLLM(model=cfg.model, base_url=cfg.base_url or "http://localhost:11434/v1")
    if cfg.backend == "claude_code":
        from video_analyzer.summarizer.claude_code_llm import ClaudeCodeLLM
        return ClaudeCodeLLM(model=cfg.model if cfg.model != "claude-sonnet-4-6" else None)
    if cfg.backend == "command_code":
        from video_analyzer.summarizer.command_code_llm import CommandCodeLLM
        # The shared default model name is Anthropic's; pass None so
        # commandcode uses its own default model unless one is configured.
        return CommandCodeLLM(model=cfg.model if cfg.model != "claude-sonnet-4-6" else None)
    raise ValueError(f"Unknown summarizer backend: {cfg.backend}")

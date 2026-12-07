"""Abstract LLM base class (text and optional vision)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class OutputTruncated(RuntimeError):
    """Raised when a backend stops generating because it hit max output tokens.

    Callers can catch this to split the input and retry, rather than silently
    using a cut-off response.
    """


class LLM(ABC):
    supports_vision: bool = False
    # Maximum output tokens per completion. Backends signal truncation by
    # raising OutputTruncated when the model stops at this ceiling.
    max_output_tokens: int = 4096

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Send a text prompt and return the completion."""

    def complete_with_images(
        self,
        prompt: str,
        images: list[np.ndarray],
        labels: list[str] | None = None,
    ) -> str:
        """Send a prompt with images. Only valid when supports_vision=True.

        `labels`, when provided, gives one label per image (e.g. "Frame at 12.0s")
        to place immediately before that image so the model can associate each
        image with its timestamp / transcript line.
        """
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

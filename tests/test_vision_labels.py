"""Tests for vision-label interleaving across summarizer backends (Q2)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from video_analyzer.summarizer.anthropic_llm import AnthropicLLM
from video_analyzer.summarizer.openai_compat_llm import OpenAICompatLLM


def _img():
    return np.zeros((4, 4, 3), dtype=np.uint8)


def test_anthropic_interleaves_labels_before_images():
    llm = AnthropicLLM(model="claude-sonnet-4-6")
    client = MagicMock()
    client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(text="ok")]
    )
    llm._client = client

    llm.complete_with_images(
        "describe", [_img(), _img()], labels=["Frame at 1.0s", "Frame at 2.0s"]
    )

    content = client.messages.create.call_args.kwargs["messages"][0]["content"]
    # text(label) → image → text(label) → image → text(prompt)
    kinds = [c["type"] for c in content]
    assert kinds == ["text", "image", "text", "image", "text"]
    assert content[0]["text"] == "Frame at 1.0s"
    assert content[2]["text"] == "Frame at 2.0s"
    assert content[4]["text"] == "describe"


def test_openai_interleaves_labels_before_images():
    llm = OpenAICompatLLM(model="x", base_url="http://x")
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
    )
    llm._client = client

    llm.complete_with_images(
        "describe", [_img(), _img()], labels=["Frame at 1.0s", "Frame at 2.0s"]
    )

    content = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
    kinds = [c["type"] for c in content]
    assert kinds == ["text", "image_url", "text", "image_url", "text"]
    assert content[0]["text"] == "Frame at 1.0s"
    assert content[4]["text"] == "describe"


def test_labels_optional_keeps_images_first():
    llm = AnthropicLLM(model="m")
    client = MagicMock()
    client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(text="ok")]
    )
    llm._client = client

    llm.complete_with_images("describe", [_img()])
    content = client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert [c["type"] for c in content] == ["image", "text"]

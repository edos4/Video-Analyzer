"""Anthropic Claude LLM — text and vision."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

from video_analyzer.summarizer.base import LLM, OutputTruncated


class AnthropicLLM(LLM):
    supports_vision = True

    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def _image_to_b64(self, image: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="JPEG", quality=85)
        return base64.standard_b64encode(buf.getvalue()).decode()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
    def complete(self, prompt: str) -> str:
        client = self._get_client()
        msg = client.messages.create(
            model=self.model,
            max_tokens=self.max_output_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        if getattr(msg, "stop_reason", None) == "max_tokens":
            raise OutputTruncated(f"{type(self).__name__} hit max_output_tokens")
        return msg.content[0].text.strip()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
    def complete_with_images(
        self,
        prompt: str,
        images: list[np.ndarray],
        labels: list[str] | None = None,
    ) -> str:
        client = self._get_client()
        content: list[dict] = []
        for i, image in enumerate(images):
            if labels and i < len(labels) and labels[i]:
                content.append({"type": "text", "text": labels[i]})
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": self._image_to_b64(image),
                },
            })
        content.append({"type": "text", "text": prompt})
        msg = client.messages.create(
            model=self.model,
            max_tokens=self.max_output_tokens,
            messages=[{"role": "user", "content": content}],
        )
        if getattr(msg, "stop_reason", None) == "max_tokens":
            raise OutputTruncated(f"{type(self).__name__} hit max_output_tokens")
        return msg.content[0].text.strip()

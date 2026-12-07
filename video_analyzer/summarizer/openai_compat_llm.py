"""OpenAI-compatible LLM — text and vision (GPT-4o, Ollama vision models, etc.)."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

from video_analyzer.summarizer.base import LLM, OutputTruncated


class OpenAICompatLLM(LLM):
    supports_vision = True

    def __init__(self, model: str = "qwen2.5:7b", base_url: str = "http://localhost:11434/v1"):
        self.model = model
        self.base_url = base_url
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url, api_key="ollama")
        return self._client

    def _image_to_data_url(self, image: np.ndarray) -> str:
        buf = io.BytesIO()
        Image.fromarray(image).save(buf, format="JPEG", quality=85)
        b64 = base64.standard_b64encode(buf.getvalue()).decode()
        return f"data:image/jpeg;base64,{b64}"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
    def complete(self, prompt: str) -> str:
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_output_tokens,
        )
        choice = resp.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            raise OutputTruncated(f"{type(self).__name__} hit max_output_tokens")
        return choice.message.content.strip()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
    def complete_with_images(
        self,
        prompt: str,
        images: list[np.ndarray],
        labels: list[str] | None = None,
    ) -> str:
        client = self._get_client()
        content: list[dict] = []
        for i, img in enumerate(images):
            if labels and i < len(labels) and labels[i]:
                content.append({"type": "text", "text": labels[i]})
            content.append({"type": "image_url", "image_url": {"url": self._image_to_data_url(img)}})
        content.append({"type": "text", "text": prompt})
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            max_tokens=self.max_output_tokens,
        )
        choice = resp.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            raise OutputTruncated(f"{type(self).__name__} hit max_output_tokens")
        return choice.message.content.strip()

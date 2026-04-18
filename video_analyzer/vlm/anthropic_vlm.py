"""Anthropic vision VLM (Claude claude-sonnet-4-6 etc.)."""

from __future__ import annotations

import asyncio
import base64
import io

import numpy as np
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

from video_analyzer.vlm.base import VLM

_DESCRIBE_PROMPT = (
    "Describe this video frame in detail. "
    "Include: visual content, any text visible, diagrams, charts, people, actions, and setting. "
    "Be specific and concise."
)


class AnthropicVLM(VLM):
    def __init__(self, model: str = "claude-sonnet-4-6"):
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.AsyncAnthropic()
        return self._client

    def _image_to_b64(self, image: np.ndarray) -> str:
        pil = Image.fromarray(image)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=85)
        return base64.standard_b64encode(buf.getvalue()).decode()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
    async def _describe_async(self, image: np.ndarray) -> str:
        import anthropic
        client = self._get_client()
        b64 = self._image_to_b64(image)
        msg = await client.messages.create(
            model=self.model,
            max_tokens=512,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                    {"type": "text", "text": _DESCRIBE_PROMPT},
                ],
            }],
        )
        return msg.content[0].text.strip()

    def describe(self, image: np.ndarray) -> str:
        return asyncio.run(self._describe_async(image))

    def describe_batch(self, images: list[np.ndarray]) -> list[str]:
        return asyncio.run(self._describe_batch_async(images))

    async def _describe_batch_async(self, images: list[np.ndarray]) -> list[str]:
        tasks = [self._describe_async(img) for img in images]
        return list(await asyncio.gather(*tasks))

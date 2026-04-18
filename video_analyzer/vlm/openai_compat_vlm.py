"""OpenAI-compatible VLM (Ollama vision models, GPT-4o, etc.)."""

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


class OpenAICompatVLM(VLM):
    def __init__(
        self,
        model: str = "qwen2.5-vl:7b",
        base_url: str = "http://localhost:11434/v1",
        concurrency: int = 4,
    ):
        self.model = model
        self.base_url = base_url
        self.concurrency = concurrency
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI(base_url=self.base_url, api_key="ollama")
        return self._client

    def _image_to_b64_url(self, image: np.ndarray) -> str:
        pil = Image.fromarray(image)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=85)
        b64 = base64.standard_b64encode(buf.getvalue()).decode()
        return f"data:image/jpeg;base64,{b64}"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
    async def _describe_async(self, image: np.ndarray, sem: asyncio.Semaphore) -> str:
        client = self._get_client()
        data_url = self._image_to_b64_url(image)
        async with sem:
            resp = await client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": _DESCRIBE_PROMPT},
                    ],
                }],
                max_tokens=512,
            )
        return resp.choices[0].message.content.strip()

    def describe(self, image: np.ndarray) -> str:
        sem = asyncio.Semaphore(self.concurrency)
        return asyncio.run(self._describe_async(image, sem))

    def describe_batch(self, images: list[np.ndarray]) -> list[str]:
        return asyncio.run(self._describe_batch_async(images))

    async def _describe_batch_async(self, images: list[np.ndarray]) -> list[str]:
        sem = asyncio.Semaphore(self.concurrency)
        tasks = [self._describe_async(img, sem) for img in images]
        return list(await asyncio.gather(*tasks))

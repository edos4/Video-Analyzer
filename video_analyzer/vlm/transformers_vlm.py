"""HuggingFace Transformers VLM — no API, runs locally (CUDA/MPS/CPU)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from video_analyzer.vlm.base import VLM

_DESCRIBE_PROMPT = (
    "Describe this video frame in detail. "
    "Include: visual content, any text visible, diagrams, charts, people, actions, and setting. "
    "Be specific and concise."
)


class TransformersVLM(VLM):
    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str | None = None,
        max_new_tokens: int = 512,
    ):
        self.model_id = model_id
        self._device = device
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        from video_analyzer.utils import get_device

        device = self._device or get_device()

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
            device_map=device,
        )
        self._model.eval()
        self._device = device

    def describe(self, image: np.ndarray) -> str:
        return self.describe_batch([image])[0]

    def describe_batch(self, images: list[np.ndarray]) -> list[str]:
        self._load()
        import torch

        results = []
        for image in images:
            pil = Image.fromarray(image)
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": pil},
                    {"type": "text", "text": _DESCRIBE_PROMPT},
                ],
            }]
            text = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text],
                images=[pil],
                return_tensors="pt",
                padding=True,
            ).to(self._device)

            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )
            # Decode only the generated tokens (not the prompt)
            generated = output_ids[:, inputs["input_ids"].shape[1]:]
            text_out = self._processor.batch_decode(generated, skip_special_tokens=True)[0]
            results.append(text_out.strip())

        return results

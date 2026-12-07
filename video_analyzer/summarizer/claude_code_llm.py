"""ClaudeCodeLLM — calls the `claude` CLI instead of the Anthropic SDK.

No API key needed in the environment; auth is handled by the Claude Code session.
Supports vision via --input-file flags for JPEG frames.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from video_analyzer.summarizer.base import LLM


class ClaudeCodeLLM(LLM):
    supports_vision = True

    def __init__(self, model: str | None = None):
        self.model = model  # None = use claude's default

    def _base_cmd(self) -> list[str]:
        cmd = ["claude", "-p"]
        if self.model:
            cmd += ["--model", self.model]
        return cmd

    def complete(self, prompt: str) -> str:
        result = subprocess.run(
            self._base_cmd() + [prompt],
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()

    def complete_with_images(
        self,
        prompt: str,
        images: list[np.ndarray],
        labels: list[str] | None = None,
    ) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            cmd = self._base_cmd()
            for i, image in enumerate(images):
                path = Path(tmp) / f"frame_{i:04d}.jpg"
                Image.fromarray(image).save(path, format="JPEG", quality=85)
                label = labels[i] if labels and i < len(labels) and labels[i] else ""
                if label:
                    cmd += ["--input-file", f"{label}: {path}"]
                else:
                    cmd += ["--input-file", str(path)]
            cmd.append(prompt)
            result = subprocess.run(
                cmd, capture_output=True, text=True, check=True,
            )
        return result.stdout.strip()

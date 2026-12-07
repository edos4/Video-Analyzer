"""CommandCodeLLM — calls the `commandcode` CLI instead of the Anthropic SDK.

No API key needed in the environment; auth is handled by the Command Code login
(or `COMMAND_CODE_API_KEY`). Runs in headless mode (`-p`) with `--yolo` so the
agent may use its file tools.

Command Code headless mode has no `--input-file` flag, so vision works by
writing each key frame into the working directory and instructing the agent to
read the files with its own file tool.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from video_analyzer.summarizer.base import LLM

# Installed under several names across platforms/packages.
_BINARY_CANDIDATES = ("commandcode", "cmd", "command-code", "cmdc")

_VISION_PREAMBLE = (
    "Key frames from this video segment are saved as image files in the current "
    "directory, in chronological order. Read each one with your read_file tool "
    "before answering.\n\n"
)


class CommandCodeLLM(LLM):
    supports_vision = True

    def __init__(self, model: str | None = None, command: str | None = None):
        self.model = model  # None = use commandcode's default model
        self.command = command or self._resolve_binary()

    @staticmethod
    def _resolve_binary() -> str:
        override = os.environ.get("COMMAND_CODE_BIN")
        if override:
            return override
        for name in _BINARY_CANDIDATES:
            found = shutil.which(name)
            if found:
                return found
        raise RuntimeError(
            "commandcode CLI not found. Install Command Code and run `commandcode login`, "
            "or set COMMAND_CODE_BIN to its path. Install: https://commandcode.ai/docs"
        )

    def _base_cmd(self) -> list[str]:
        cmd = [self.command, "-p", "--yolo", "--no-session", "--skip-onboarding"]
        if self.model:
            cmd += ["-m", self.model]
        return cmd

    def _invoke(self, prompt: str, cwd: str) -> str:
        # A throwaway cwd keeps the target project's AGENTS.md, MCP servers, and
        # settings out of the summarization prompt — and, for vision, places the
        # frame files inside the agent's workspace.
        proc = subprocess.run(
            self._base_cmd(),
            input=prompt,
            cwd=cwd,
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            detail = proc.stderr.strip() or proc.stdout.strip() or "no output"
            raise RuntimeError(
                f"commandcode exited with code {proc.returncode}: {detail[:2000]}"
            )
        return proc.stdout.strip()

    def complete(self, prompt: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            return self._invoke(prompt, tmp)

    def complete_with_images(
        self,
        prompt: str,
        images: list[np.ndarray],
        labels: list[str] | None = None,
    ) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            names: list[str] = []
            for i, image in enumerate(images):
                name = f"frame_{i:04d}.jpg"
                Image.fromarray(image).save(Path(tmp) / name, format="JPEG", quality=85)
                names.append(name)

            lines = []
            for i, name in enumerate(names):
                label = labels[i] if labels and i < len(labels) and labels[i] else ""
                lines.append(f"- {label + ': ' if label else ''}{name}")
            listing = "\n".join(lines)
            full_prompt = f"{_VISION_PREAMBLE}{listing}\n\n{prompt}"
            return self._invoke(full_prompt, tmp)

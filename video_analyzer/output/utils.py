"""Shared helpers for output writers."""

from __future__ import annotations

import base64
from pathlib import Path

from video_analyzer.models import KeyFrame


def ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def image_to_b64(image_bytes: bytes) -> str:
    return base64.standard_b64encode(image_bytes).decode()


def save_frame(image_bytes: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(image_bytes)


def safe_chapter_title(title: str | None, index: int) -> str:
    return (title or f"Chapter_{index}").replace(" ", "_").replace("/", "_")[:40]


def frame_filename(frame: KeyFrame) -> str:
    return f"frame_{frame.frame_idx:05d}_{ts(frame.timestamp).replace(':', 'm', 1).replace(':', 's')}.jpg"

"""Shared dataclasses used throughout the pipeline."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TranscriptSegment:
    text: str
    start: float  # seconds
    end: float    # seconds


@dataclass
class KeyFrame:
    frame_idx: int
    timestamp: float
    image: bytes              # JPEG-encoded RGB bytes — compact in RAM, decode on demand
    description: str | None = None  # VLM output (optional)

    @property
    def decoded_image(self) -> np.ndarray:
        """Decode JPEG bytes → HWC RGB uint8 ndarray."""
        from PIL import Image
        return np.array(Image.open(io.BytesIO(self.image)))


@dataclass
class AlignedFrame:
    frame: KeyFrame
    segments: list[TranscriptSegment] = field(default_factory=list)
    image_embedding: np.ndarray | None = None  # SigLIP2 — image RAG + dedup Phase 2 + chapter breakpoints
    text_embedding: np.ndarray | None = None   # BGE-M3  — text→text RAG


@dataclass
class Chapter:
    frames: list[AlignedFrame]
    start_time: float
    end_time: float
    title: str | None = None


@dataclass
class VideoMetadata:
    title: str
    duration: float                 # seconds
    uploader: str | None = None
    upload_date: str | None = None
    source_url: str | None = None
    native_chapters: list[dict] = field(default_factory=list)
    video_id: str | None = None     # stable store key (YouTube id or file-derived)


@dataclass
class PipelineWarnings:
    warnings: list[str] = field(default_factory=list)

    def add(self, msg: str) -> None:
        self.warnings.append(msg)

    def __bool__(self) -> bool:
        return bool(self.warnings)

"""Abstract store base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from video_analyzer.models import AlignedFrame


class Store(ABC):
    @abstractmethod
    def upsert(self, frames: list["AlignedFrame"], video_id: str, video_title: str) -> None:
        """Insert or replace all frames for a video, keyed by video_id."""

    @abstractmethod
    def query_by_text_embedding(self, query_embedding: "np.ndarray", top_k: int = 5) -> list[dict]:  # noqa: F821
        """Return top_k rows by cosine similarity on text_embedding."""

    @abstractmethod
    def query_by_image_embedding(self, query_embedding: "np.ndarray", top_k: int = 5) -> list[dict]:  # noqa: F821
        """Return top_k rows by cosine similarity on image_embedding."""

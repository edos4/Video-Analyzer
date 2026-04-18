"""Abstract base class for transcript providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from video_analyzer.models import TranscriptSegment


class TranscriptProvider(ABC):
    @abstractmethod
    def transcribe(self, video_path: Path, url: str | None = None) -> list[TranscriptSegment]:
        """Return a list of TranscriptSegments with start/end in seconds."""


def build_providers(config: "Config") -> list[TranscriptProvider]:  # noqa: F821
    """Instantiate transcript providers in the configured order."""
    from video_analyzer.config import Config
    from video_analyzer.transcript.whisper import WhisperProvider
    from video_analyzer.transcript.youtube import YouTubeCaptionsProvider

    providers: list[TranscriptProvider] = []
    for name in config.transcript.providers:
        if name == "youtube_captions":
            providers.append(YouTubeCaptionsProvider())
        elif name == "whisper":
            providers.append(WhisperProvider(model_size=config.transcript.whisper_model))
        else:
            raise ValueError(f"Unknown transcript provider: {name}")
    return providers

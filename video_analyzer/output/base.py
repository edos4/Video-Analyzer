"""Abstract OutputWriter base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from video_analyzer.models import Chapter, VideoMetadata
from video_analyzer.summarizer.map_reduce import ChapterSummary


class OutputWriter(ABC):
    @abstractmethod
    def write(
        self,
        chapters: list[Chapter],
        chapter_summaries: list[ChapterSummary],
        final_summary: str,
        metadata: VideoMetadata,
        output_path: Path,
        warnings: list[str] | None = None,
    ) -> Path:
        """Write output and return the path to the primary output file."""


def build_writer(config: "Config") -> OutputWriter:  # noqa: F821
    fmt = config.output.format
    if fmt == "markdown":
        from video_analyzer.output.markdown import MarkdownWriter
        return MarkdownWriter()
    if fmt == "html":
        from video_analyzer.output.html import HTMLWriter
        return HTMLWriter(images=config.output.images)
    if fmt == "json":
        from video_analyzer.output.json_export import JSONWriter
        return JSONWriter()
    raise ValueError(f"Unknown output format: {fmt}")

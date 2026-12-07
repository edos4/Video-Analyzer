"""Tests for the preflight report (E6: chunk count + chapter count)."""

from __future__ import annotations

import io
from contextlib import redirect_stdout

from video_analyzer.config import Config
from video_analyzer.models import (
    AlignedFrame,
    Chapter,
    KeyFrame,
    TranscriptSegment,
    VideoMetadata,
)
from video_analyzer.pipeline import _print_preflight


def _af(i: int, t: float) -> AlignedFrame:
    k = KeyFrame(frame_idx=i, timestamp=t, image=b"\xff\xd8")
    return AlignedFrame(frame=k, segments=[TranscriptSegment("word " * 5, t, t + 3)])


def _report(aligned, chapters, chunk_size=10) -> str:
    cfg = Config(profile="full")
    cfg.summarizer.chunk_size = chunk_size
    buf = io.StringIO()
    with redirect_stdout(buf):
        _print_preflight(aligned, chapters, cfg, VideoMetadata(title="T", duration=100.0))
    return buf.getvalue()


def test_chunk_count_uses_ceiling_not_floor():
    """Regression (E6): 25 frames at chunk_size 10 is 3 chunks, not 2."""
    aligned = [_af(i, i * 4.0) for i in range(25)]
    chapters = [Chapter(frames=aligned, start_time=0.0, end_time=100.0)]
    out = _report(aligned, chapters, chunk_size=10)
    assert "Map chunks:     3" in out


def test_multiple_chapters_counted():
    aligned = [_af(i, i * 4.0) for i in range(25)]
    chapters = [
        Chapter(frames=aligned[:10], start_time=0.0, end_time=40.0),
        Chapter(frames=aligned[10:20], start_time=40.0, end_time=80.0),
        Chapter(frames=aligned[20:], start_time=80.0, end_time=100.0),
    ]
    out = _report(aligned, chapters, chunk_size=10)
    assert "Chapters:       3" in out
    assert "Map chunks:     3" in out


def test_empty_aligned_does_not_crash():
    out = _report([], [], chunk_size=10)
    assert "=== Preflight Report ===" in out

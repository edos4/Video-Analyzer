"""Tests for map-reduce: truncation handling, caching, hierarchical reduce."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

from video_analyzer.models import AlignedFrame, Chapter, KeyFrame, TranscriptSegment, VideoMetadata
from video_analyzer.summarizer.base import LLM, OutputTruncated
from video_analyzer.summarizer.map_reduce import map_reduce


class _FakeLLM(LLM):
    supports_vision = False

    def __init__(self, truncate_first: int = 0):
        self.calls: list[str] = []
        self._truncate_remaining = truncate_first

    def complete(self, prompt: str) -> str:
        self.calls.append(prompt)
        if self._truncate_remaining > 0:
            self._truncate_remaining -= 1
            raise OutputTruncated("capped")
        return f"SUMMARY[{len(self.calls)}]"


def _chapter(n_frames: int, title: str | None = None) -> Chapter:
    frames = []
    for i in range(n_frames):
        kf = KeyFrame(frame_idx=i, timestamp=float(i * 5), image=b"\xff\xd8")
        af = AlignedFrame(frame=kf, segments=[TranscriptSegment(f"word{i}", i * 5.0, i * 5.0 + 4)])
        frames.append(af)
    return Chapter(frames=frames, start_time=0.0, end_time=n_frames * 5.0, title=title)


def _meta() -> VideoMetadata:
    return VideoMetadata(title="T", duration=100.0)


# ── Q3: truncation splits instead of silently losing output ───────────────────

def test_truncation_splits_chunk_and_completes():
    llm = _FakeLLM(truncate_first=1)  # first map call truncates
    chapters = [_chapter(4, title="Ch")]  # chunk_size default 10 → 1 chunk

    summaries, final = map_reduce(chapters, llm, _meta(), chunk_size=10)

    # The truncated chunk was retried as halves (2 extra calls) plus reduces.
    assert summaries[0].summary  # got a summary despite truncation
    assert len(llm.calls) >= 3


def test_truncation_single_frame_reraises():
    llm = _FakeLLM(truncate_first=1)
    chapters = [_chapter(1, title="Ch")]
    with pytest.raises(OutputTruncated):
        map_reduce(chapters, llm, _meta(), chunk_size=10)


# ── Q5: map-output cache ─────────────────────────────────────────────────────

def test_map_outputs_cached_across_runs(tmp_path: Path):
    chapters = [_chapter(4, title="Ch")]
    llm1 = _FakeLLM()
    map_reduce(chapters, llm1, _meta(), chunk_size=10, cache_dir=tmp_path)
    first_call_count = len(llm1.calls)
    assert first_call_count > 0

    # Second run with a fresh LLM should hit cache for the map/name/reduce steps.
    llm2 = _FakeLLM()
    map_reduce(chapters, llm2, _meta(), chunk_size=10, cache_dir=tmp_path)
    assert len(llm2.calls) == 0


def test_no_cache_dir_means_no_caching():
    chapters = [_chapter(4, title="Ch")]
    llm1 = _FakeLLM()
    map_reduce(chapters, llm1, _meta(), chunk_size=10, cache_dir=None)
    llm2 = _FakeLLM()
    map_reduce(chapters, llm2, _meta(), chunk_size=10, cache_dir=None)
    # Without a cache dir, both runs make calls.
    assert len(llm1.calls) > 0 and len(llm2.calls) > 0


# ── Q5: parallel chunks ──────────────────────────────────────────────────────

def test_parallel_chunks_all_mapped():
    chapters = [_chapter(30, title="Ch")]
    llm = _FakeLLM()
    map_reduce(chapters, llm, _meta(), chunk_size=5, max_workers=4)
    # The map prompt's opening line is unique to the map stage.
    map_calls = [c for c in llm.calls if c.startswith("You are analyzing a segment")]
    assert len(map_calls) == 6  # 30 frames / 5


# ── Q6: hierarchical reduce when oversized ───────────────────────────────────

def test_oversized_reduce_splits_hierarchically_and_warns():
    # Tiny context so the reduce prompt overflows and must recurse.
    chapters = [_chapter(6, title="Ch")]
    llm = _FakeLLM()
    warnings: list[str] = []

    summaries, final = map_reduce(
        chapters, llm, _meta(), chunk_size=2,
        model_context_tokens=200, max_context_fraction=0.01,  # ~2 tokens budget
        warnings=warnings,
    )
    assert summaries[0].summary
    assert any("context limit" in w or "hierarchically" in w for w in warnings)


def test_no_warning_when_within_context():
    chapters = [_chapter(4, title="Ch")]
    llm = _FakeLLM()
    warnings: list[str] = []
    map_reduce(chapters, llm, _meta(), chunk_size=10, warnings=warnings)
    assert warnings == []


# ── basic behavior ───────────────────────────────────────────────────────────

def test_empty_chapters():
    llm = _FakeLLM()
    summaries, final = map_reduce([], llm, _meta())
    assert summaries == []
    assert final == ""

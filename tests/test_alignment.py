"""Unit tests for transcript alignment."""

import numpy as np
import pytest
from video_analyzer.alignment.aligner import align, _nearest_index
from video_analyzer.models import KeyFrame, TranscriptSegment


def _make_frame(idx, ts):
    return KeyFrame(frame_idx=idx, timestamp=ts, image=np.zeros((10, 10, 3), dtype=np.uint8))


def test_basic_alignment():
    frames = [_make_frame(i, float(i * 5)) for i in range(5)]  # 0, 5, 10, 15, 20s
    segments = [
        TranscriptSegment("hello", 0.0, 4.0),   # → frame 0
        TranscriptSegment("world", 8.0, 12.0),  # → frame 2 (10s)
        TranscriptSegment("end",   18.0, 22.0), # → frame 4 (20s) overlap
    ]
    aligned = align(frames, segments)
    assert len(aligned) == 5

    texts_0 = [s.text for s in aligned[0].segments]
    assert "hello" in texts_0

    texts_2 = [s.text for s in aligned[2].segments]
    assert "world" in texts_2

    texts_4 = [s.text for s in aligned[4].segments]
    assert "end" in texts_4


def test_all_segments_covered():
    frames = [_make_frame(i, float(i * 10)) for i in range(4)]  # 0, 10, 20, 30s
    segments = [TranscriptSegment(f"seg{i}", float(i * 3), float(i * 3 + 2)) for i in range(20)]
    aligned = align(frames, segments)
    all_texts = {s.text for af in aligned for s in af.segments}
    expected = {f"seg{i}" for i in range(20)}
    assert all_texts == expected


def test_empty_transcript():
    frames = [_make_frame(0, 0.0), _make_frame(1, 5.0)]
    aligned = align(frames, [])
    assert all(len(af.segments) == 0 for af in aligned)


def test_nearest_index():
    timestamps = [0.0, 5.0, 10.0, 15.0]
    assert _nearest_index(timestamps, 1.0) == 0   # closer to 0 (dist 1 vs 4)
    assert _nearest_index(timestamps, 3.0) == 1   # closer to 5 (dist 2 vs 3)
    assert _nearest_index(timestamps, 7.0) == 1   # closer to 5 (dist 2 vs 3)
    assert _nearest_index(timestamps, 12.0) == 2  # closer to 10 (dist 2 vs 3)

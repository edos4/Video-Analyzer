"""Unit tests for transcript alignment."""

import numpy as np
import pytest
from video_analyzer.alignment.aligner import align, _nearest_index, _frame_at
from video_analyzer.models import KeyFrame, TranscriptSegment


def _make_frame(idx, ts):
    return KeyFrame(frame_idx=idx, timestamp=ts, image=np.zeros((10, 10, 3), dtype=np.uint8))


def test_basic_alignment():
    frames = [_make_frame(i, float(i * 5)) for i in range(5)]  # 0, 5, 10, 15, 20s
    segments = [
        TranscriptSegment("hello", 0.0, 4.0),   # starts 0 → frame 0
        TranscriptSegment("world", 8.0, 12.0),  # starts 8 → frame 5s (index 1)
        TranscriptSegment("end",   18.0, 22.0), # starts 18 → frame 15s (index 3)
    ]
    aligned = align(frames, segments)
    assert len(aligned) == 5

    assert [s.text for s in aligned[0].segments] == ["hello"]
    assert [s.text for s in aligned[1].segments] == ["world"]
    assert [s.text for s in aligned[3].segments] == ["end"]


def test_segment_assigned_once_not_repeated():
    """Regression: a segment spanning several frames must appear on exactly one frame."""
    frames = [_make_frame(i, float(i * 5)) for i in range(5)]  # 0,5,10,15,20s
    seg = TranscriptSegment("a long sentence spanning frames", 2.0, 17.0)
    aligned = align(frames, [seg])

    owners = [af for af in aligned if af.segments]
    assert len(owners) == 1                      # exactly one frame owns it
    assert owners[0] is aligned[0]               # the frame on screen at start (2s → 0s)
    assert sum(len(af.segments) for af in aligned) == 1


def test_all_segments_covered():
    frames = [_make_frame(i, float(i * 10)) for i in range(4)]  # 0, 10, 20, 30s
    segments = [TranscriptSegment(f"seg{i}", float(i * 3), float(i * 3 + 2)) for i in range(20)]
    aligned = align(frames, segments)
    all_texts = {s.text for af in aligned for s in af.segments}
    expected = {f"seg{i}" for i in range(20)}
    assert all_texts == expected


def test_segment_before_first_and_after_last_frame_clamped():
    frames = [_make_frame(0, 5.0), _make_frame(1, 10.0)]
    aligned = align(frames, [
        TranscriptSegment("early", 0.0, 1.0),   # before first frame → frame 0
        TranscriptSegment("late", 50.0, 51.0),  # after last frame → last frame
    ])
    assert [s.text for s in aligned[0].segments] == ["early"]
    assert [s.text for s in aligned[1].segments] == ["late"]


def test_empty_transcript():
    frames = [_make_frame(0, 0.0), _make_frame(1, 5.0)]
    aligned = align(frames, [])
    assert all(len(af.segments) == 0 for af in aligned)


def test_frame_at():
    ts = [0.0, 5.0, 10.0, 15.0]
    assert _frame_at(ts, 0.0) == 0
    assert _frame_at(ts, 4.9) == 0
    assert _frame_at(ts, 5.0) == 1
    assert _frame_at(ts, 12.0) == 2
    assert _frame_at(ts, 99.0) == 3
    assert _frame_at(ts, -3.0) == 0


def test_nearest_index():
    timestamps = [0.0, 5.0, 10.0, 15.0]
    assert _nearest_index(timestamps, 1.0) == 0   # closer to 0 (dist 1 vs 4)
    assert _nearest_index(timestamps, 3.0) == 1   # closer to 5 (dist 2 vs 3)
    assert _nearest_index(timestamps, 7.0) == 1   # closer to 5 (dist 2 vs 3)
    assert _nearest_index(timestamps, 12.0) == 2  # closer to 10 (dist 2 vs 3)

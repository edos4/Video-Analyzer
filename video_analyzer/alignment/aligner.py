"""Align transcript segments to key frames."""

from __future__ import annotations

import bisect

from video_analyzer.models import AlignedFrame, KeyFrame, TranscriptSegment


def align(
    frames: list[KeyFrame],
    segments: list[TranscriptSegment],
) -> list[AlignedFrame]:
    """Assign each transcript segment to exactly one frame.

    A segment belongs to the frame that is on screen when the segment starts —
    i.e. the most recent keyframe at or before `segment.start`. This keeps each
    segment in one place instead of repeating it across every frame that happens
    to fall inside its time span (which duplicated text in prompts and inflated
    token counts).

    Segments starting before the first frame attach to the first frame; segments
    after the last frame attach to the last frame. Every segment still appears
    on exactly one frame.
    """
    if not frames:
        return []

    aligned = [AlignedFrame(frame=f) for f in frames]
    timestamps = [f.timestamp for f in frames]

    for seg in segments:
        aligned[_frame_at(timestamps, seg.start)].segments.append(seg)

    return aligned


def _frame_at(timestamps: list[float], t: float) -> int:
    """Index of the frame showing at time `t` (last timestamp <= t, clamped)."""
    i = bisect.bisect_right(timestamps, t) - 1
    if i < 0:
        return 0
    if i >= len(timestamps):
        return len(timestamps) - 1
    return i


def _nearest_index(timestamps: list[float], target: float) -> int:
    """Return index of the timestamp closest to target (O(log n) via bisect)."""
    i = bisect.bisect_left(timestamps, target)
    if i == 0:
        return 0
    if i == len(timestamps):
        return len(timestamps) - 1
    # Compare the two candidates around the insertion point
    if timestamps[i] - target < target - timestamps[i - 1]:
        return i
    return i - 1

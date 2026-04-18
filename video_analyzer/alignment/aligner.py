"""Align transcript segments to key frames via time-overlap."""

from __future__ import annotations

import bisect

from video_analyzer.models import AlignedFrame, KeyFrame, TranscriptSegment


def align(
    frames: list[KeyFrame],
    segments: list[TranscriptSegment],
) -> list[AlignedFrame]:
    """Assign transcript segments to frames.

    A segment is assigned to every frame whose timestamp falls within
    [segment.start, segment.end]. Segments that fall in gaps between frames
    are assigned to the nearest frame. Every segment is guaranteed to appear
    on at least one frame.
    """
    if not frames:
        return []

    aligned = [AlignedFrame(frame=f) for f in frames]
    timestamps = [f.timestamp for f in frames]

    for seg in segments:
        # Binary search for frames within [seg.start, seg.end]
        lo = bisect.bisect_left(timestamps, seg.start)
        hi = bisect.bisect_right(timestamps, seg.end)

        if lo < hi:
            for i in range(lo, hi):
                aligned[i].segments.append(seg)
        else:
            # Gap: assign to nearest frame
            aligned[_nearest_index(timestamps, (seg.start + seg.end) / 2)].segments.append(seg)

    return aligned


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

"""Chapter detection via sequential embedding breakpoints or native yt-dlp chapters."""

from __future__ import annotations

from video_analyzer.models import AlignedFrame, Chapter, VideoMetadata


def build_chapters(
    frames: list[AlignedFrame],
    metadata: VideoMetadata,
    breakpoint_threshold: float = 0.85,
    min_chapter_duration: float = 30.0,
) -> list[Chapter]:
    """Return chapters from native markers if available, otherwise detect breakpoints."""
    if metadata.native_chapters:
        return _from_native_chapters(frames, metadata.native_chapters, metadata.duration)
    return _detect_breakpoints(frames, breakpoint_threshold, min_chapter_duration, metadata.duration)


def _from_native_chapters(
    frames: list[AlignedFrame],
    native_chapters: list[dict],
    video_duration: float,
) -> list[Chapter]:
    """Partition frames into chapters using yt-dlp chapter timestamps."""
    chapters: list[Chapter] = []

    for i, ch in enumerate(native_chapters):
        start = float(ch.get("start_time", 0))
        # end_time may or may not be present
        if i + 1 < len(native_chapters):
            end = float(native_chapters[i + 1].get("start_time", video_duration))
        else:
            end = float(ch.get("end_time", video_duration)) or video_duration

        ch_frames = [af for af in frames if start <= af.frame.timestamp < end]
        chapters.append(Chapter(
            frames=ch_frames,
            start_time=start,
            end_time=end,
            title=ch.get("title"),
        ))

    # Catch any frames before first chapter
    if native_chapters:
        first_start = float(native_chapters[0].get("start_time", 0))
        orphans = [af for af in frames if af.frame.timestamp < first_start]
        if orphans:
            chapters.insert(0, Chapter(
                frames=orphans,
                start_time=0.0,
                end_time=first_start,
                title="Introduction",
            ))

    return [c for c in chapters if c.frames]


def _detect_breakpoints(
    frames: list[AlignedFrame],
    threshold: float,
    min_duration: float,
    video_duration: float,
) -> list[Chapter]:
    """Sequential cosine similarity breakpoint detection on image embeddings."""
    import numpy as np

    if not frames:
        return []

    # Check if image embeddings are available
    has_embeddings = any(af.image_embedding is not None for af in frames)
    if not has_embeddings:
        # No embeddings — treat the whole video as one chapter
        return [Chapter(
            frames=frames,
            start_time=frames[0].frame.timestamp,
            end_time=video_duration,
        )]

    # Collect embeddings; frames without embeddings inherit from nearest
    embeddings = _fill_missing_embeddings([af.image_embedding for af in frames])

    from video_analyzer.utils import normalize_embeddings
    embeddings = normalize_embeddings(embeddings)

    # Compute consecutive cosine similarities
    sims = np.sum(embeddings[:-1] * embeddings[1:], axis=1)

    # Find breakpoints: similarity drops below threshold
    breakpoints = [0]
    for i, sim in enumerate(sims):
        if sim < threshold:
            candidate_start = frames[i + 1].frame.timestamp
            # Enforce min_chapter_duration
            last_bp_time = frames[breakpoints[-1]].frame.timestamp
            if candidate_start - last_bp_time >= min_duration:
                breakpoints.append(i + 1)

    breakpoints.append(len(frames))  # sentinel

    chapters: list[Chapter] = []
    for i in range(len(breakpoints) - 1):
        start_idx = breakpoints[i]
        end_idx = breakpoints[i + 1]
        ch_frames = frames[start_idx:end_idx]
        start_time = ch_frames[0].frame.timestamp
        end_time = ch_frames[-1].frame.timestamp if i < len(breakpoints) - 2 else video_duration
        chapters.append(Chapter(frames=ch_frames, start_time=start_time, end_time=end_time))

    return chapters


def _fill_missing_embeddings(embeddings: list) -> "np.ndarray":
    """Forward-fill None embeddings, then backward-fill any leading Nones."""
    import numpy as np

    filled = list(embeddings)
    # Forward fill
    last = None
    for i, e in enumerate(filled):
        if e is not None:
            last = e
        elif last is not None:
            filled[i] = last
    # Backward fill any leading Nones; track whether any non-None exists
    last = None
    for i in range(len(filled) - 1, -1, -1):
        if filled[i] is not None:
            last = filled[i]
        elif last is not None:
            filled[i] = last

    if last is None:
        return np.zeros((len(filled), 1), dtype=np.float32)

    return np.stack(filled).astype(np.float32)

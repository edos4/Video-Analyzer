"""Chapter detection from native markers or embedding/lexical cohesion breakpoints."""

from __future__ import annotations

from video_analyzer.models import AlignedFrame, Chapter, VideoMetadata


def build_chapters(
    frames: list[AlignedFrame],
    metadata: VideoMetadata,
    breakpoint_threshold: float = 0.85,
    min_chapter_duration: float = 30.0,
) -> list[Chapter]:
    """Return chapters from native markers if available, otherwise detect boundaries.

    Detection uses a windowed (TextTiling-style) cohesion score so it catches
    topic shifts in speech, not just hard visual cuts. In priority order it uses
    text embeddings (BGE-M3, full profile), then image embeddings, then a
    lexical term-overlap score over the transcript. The lexical path means the
    `standard` profile — which has no embeddings — still gets real chapters
    instead of one giant chapter.
    """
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


# --------------------------------------------------------------------------- #
# Cohesion-based breakpoint detection
# --------------------------------------------------------------------------- #

def _detect_breakpoints(
    frames: list[AlignedFrame],
    threshold: float,
    min_duration: float,
    video_duration: float,
) -> list[Chapter]:
    """TextTiling-style boundary detection on the best available signal.

    `threshold` is interpreted as the number of standard deviations above the
    mean boundary depth at which a gap counts as a chapter boundary.
    """
    import numpy as np

    if not frames:
        return []

    vectors, _source = _feature_vectors(frames)
    if vectors is None:
        return [_single_chapter(frames, video_duration)]

    sims = _windowed_similarity(vectors)
    if sims.size == 0:
        return [_single_chapter(frames, video_duration)]

    depths = _depth_scores(sims)
    if depths.size == 0 or float(depths.max()) <= 0.0:
        return [_single_chapter(frames, video_duration)]

    cut = float(depths.mean()) + max(0.5, threshold) * float(depths.std())

    # A topic transition raises the depth across a *run* of adjacent gaps, not
    # one. Collapse each contiguous above-cut run to its deepest gap so a single
    # transition yields a single boundary instead of several.
    candidates = _peak_candidate_indices(depths, cut)

    # Accept a candidate only if it respects min_duration on both sides, so no
    # chapter (including the last) is shorter than the floor.
    breakpoints = [0]
    for i in candidates:
        start = frames[i + 1].frame.timestamp
        last = frames[breakpoints[-1]].frame.timestamp
        if start - last >= min_duration and video_duration - start >= min_duration:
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


def _peak_candidate_indices(depths: "np.ndarray", cut: float) -> list[int]:
    """Return the deepest gap index of each contiguous run above `cut`."""
    candidates: list[int] = []
    run_start: int | None = None
    for i, d in enumerate(depths):
        above = d >= cut
        if above and run_start is None:
            run_start = i
        if not above and run_start is not None:
            run = depths[run_start:i]
            candidates.append(run_start + int(run.argmax()))
            run_start = None
    if run_start is not None:
        run = depths[run_start:]
        candidates.append(run_start + int(run.argmax()))
    return candidates


def _single_chapter(frames: list[AlignedFrame], video_duration: float) -> Chapter:
    return Chapter(
        frames=frames,
        start_time=frames[0].frame.timestamp,
        end_time=video_duration,
    )


def _depth_scores(sims: "np.ndarray") -> "np.ndarray":
    """Depth score per gap: how far a similarity valley drops below the
    surrounding peaks (TextTiling). Scale-invariant across encoders, so it
    works the same for text embeddings, image embeddings, and lexical vectors.
    """
    import numpy as np

    n = len(sims)
    depths = np.zeros(n, dtype=np.float32)
    for i in range(n):
        # Left peak: climb back over each rising step until the peak falls off.
        left_peak = sims[i]
        j = i - 1
        while j >= 0 and sims[j] >= left_peak:
            left_peak = sims[j]
            j -= 1
        # Right peak: climb forward over each rising step until the peak falls off.
        right_peak = sims[i]
        k = i + 1
        while k < n and sims[k] >= right_peak:
            right_peak = sims[k]
            k += 1
        depths[i] = max(0.0, (left_peak - sims[i]) + (right_peak - sims[i]))
    return depths


def _feature_vectors(frames: list[AlignedFrame]) -> tuple["np.ndarray | None", str]:
    """Pick the best available per-frame signal and return (vectors, source)."""
    text_embs = [af.text_embedding for af in frames]
    if any(e is not None for e in text_embs):
        from video_analyzer.utils import normalize_embeddings
        return normalize_embeddings(_fill_missing_embeddings(text_embs)), "text"

    image_embs = [af.image_embedding for af in frames]
    if any(e is not None for e in image_embs):
        from video_analyzer.utils import normalize_embeddings
        return normalize_embeddings(_fill_missing_embeddings(image_embs)), "image"

    texts = [" ".join(s.text for s in af.segments) for af in frames]
    if any(t.strip() for t in texts):
        return _lexical_vectors(texts), "lexical"

    return None, "none"


def _windowed_similarity(vectors: "np.ndarray") -> "np.ndarray":
    """Cosine similarity between the mean of left and right windows at each gap.

    Comparing windows (not single consecutive frames) smooths noise and makes
    the score sensitive to sustained topic changes rather than single frames.
    """
    import numpy as np

    n = len(vectors)
    if n < 2:
        return np.array([], dtype=np.float32)

    window = max(1, min(10, n // 10))
    sims = np.empty(n - 1, dtype=np.float32)
    for i in range(n - 1):
        left = vectors[max(0, i - window + 1):i + 1].mean(axis=0)
        right = vectors[i + 1:min(n, i + 1 + window)].mean(axis=0)
        sims[i] = _cosine(left, right)
    return sims


def _cosine(a: "np.ndarray", b: "np.ndarray") -> float:
    import numpy as np

    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _adaptive_cut(sims: "np.ndarray", threshold: float) -> float:
    """Cut below the distribution's deep valleys, capped by the config threshold."""
    mu = float(sims.mean())
    sd = float(sims.std())
    return min(threshold, mu - 0.5 * sd)


def _lexical_vectors(texts: list[str]) -> "np.ndarray":
    """TF-IDF bag-of-words vectors per frame — no model needed (standard profile)."""
    import math
    import re

    import numpy as np

    tokenized = [re.findall(r"[a-z0-9']+", t.lower()) for t in texts]
    df: dict[str, int] = {}
    for toks in tokenized:
        for w in set(toks):
            df[w] = df.get(w, 0) + 1

    if not df:
        return np.zeros((len(texts), 1), dtype=np.float32)

    vocab = {w: i for i, w in enumerate(df)}
    n = len(texts)
    idf = {w: math.log((1 + n) / (1 + d)) + 1.0 for w, d in df.items()}

    mat = np.zeros((n, len(vocab)), dtype=np.float32)
    for i, toks in enumerate(tokenized):
        for w in toks:
            mat[i, vocab[w]] += idf[w]

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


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

"""Tests for chapter detection (B4 standard profile, Q4 topic-shift detection)."""

from __future__ import annotations

import numpy as np

from video_analyzer.alignment.chapters import (
    build_chapters,
    _depth_scores,
    _lexical_vectors,
    _windowed_similarity,
)
from video_analyzer.models import AlignedFrame, KeyFrame, TranscriptSegment, VideoMetadata


def _af(idx: int, ts: float, text: str = "", text_emb=None, img_emb=None) -> AlignedFrame:
    kf = KeyFrame(frame_idx=idx, timestamp=ts, image=b"\xff\xd8")
    af = AlignedFrame(frame=kf)
    if text:
        af.segments = [TranscriptSegment(text, ts, ts + 4)]
    af.text_embedding = text_emb
    af.image_embedding = img_emb
    return af


def _topic_frames(topics: list[str], per_topic: int, step: float = 10.0) -> list[AlignedFrame]:
    """Frames whose transcript text belongs to sequential topics."""
    vocab = {
        "cooking": "pan saute boil recipe knife garlic onion simmer sauce",
        "finance": "stock bond yield interest dividend portfolio equity market",
        "music": "guitar chord melody rhythm tempo harmony scale bass",
    }
    frames = []
    i = 0
    ts = 0.0
    for topic in topics:
        for k in range(per_topic):
            frames.append(_af(i, ts, text=f"{vocab[topic]} note{k}"))
            i += 1
            ts += step
    return frames


# ── native chapters ──────────────────────────────────────────────────────────

def test_native_chapters_used_directly():
    frames = [_af(i, float(i * 10)) for i in range(8)]
    meta = VideoMetadata(
        title="t", duration=80.0,
        native_chapters=[
            {"start_time": 0, "end_time": 40, "title": "Intro"},
            {"start_time": 40, "end_time": 80, "title": "Body"},
        ],
    )
    chapters = build_chapters(frames, meta)
    assert [c.title for c in chapters] == ["Intro", "Body"]
    assert sum(len(c.frames) for c in chapters) == 8


# ── B4: standard profile (lexical fallback, no embeddings) ───────────────────

def test_standard_profile_detects_chapters_from_transcript_without_embeddings():
    """Regression: with no embeddings the video must not collapse to one chapter."""
    frames = _topic_frames(["cooking", "finance", "music"], per_topic=8, step=10.0)
    meta = VideoMetadata(title="t", duration=240.0)

    chapters = build_chapters(frames, meta, breakpoint_threshold=0.5, min_chapter_duration=30.0)

    assert len(chapters) > 1, "expected topic shifts to produce multiple chapters"
    # every frame is preserved exactly once, in order
    flat = [af for c in chapters for af in c.frames]
    assert flat == frames


def test_single_topic_stays_one_chapter():
    frames = _topic_frames(["cooking"], per_topic=10, step=10.0)
    meta = VideoMetadata(title="t", duration=100.0)
    chapters = build_chapters(frames, meta, breakpoint_threshold=0.5, min_chapter_duration=30.0)
    assert len(chapters) == 1


def test_min_chapter_duration_respected():
    frames = _topic_frames(["cooking", "finance", "music"], per_topic=8, step=10.0)
    meta = VideoMetadata(title="t", duration=240.0)
    chapters = build_chapters(frames, meta, breakpoint_threshold=0.5, min_chapter_duration=60.0)
    for c in chapters:
        assert c.end_time - c.start_time >= 60.0 or len(chapters) == 1


def test_contiguous_boundary_run_collapses_to_one():
    """Regression: a topic transition raises depth across several adjacent gaps;
    they must collapse to a single boundary, not over-segment into tiny chapters."""
    import numpy as np
    from video_analyzer.alignment.chapters import _peak_candidate_indices

    depths = np.array([0, 0, 0.9, 1.2, 1.0, 0.8, 0, 0, 0.7, 0.9, 0], dtype=np.float32)
    peaks = _peak_candidate_indices(depths, cut=0.5)
    assert peaks == [3, 9]  # deepest of each run


def test_default_config_produces_valid_chapters():
    """At the shipped defaults (threshold 0.85, min 30s) a 3-topic video yields
    ~3 chapters and never a sub-30s chapter."""
    frames = _topic_frames(["cooking", "finance", "music"], per_topic=20, step=10.0)
    meta = VideoMetadata(title="t", duration=600.0)
    chapters = build_chapters(frames, meta)  # defaults
    assert len(chapters) >= 2
    for c in chapters:
        assert c.end_time - c.start_time >= 30.0


# ── Q4: text embeddings (full profile) ───────────────────────────────────────

def test_text_embeddings_produce_topic_split():
    # Three clusters of orthogonal-ish embeddings → clear valleys between them.
    rng = np.random.default_rng(0)
    bases = [np.eye(4)[i] for i in range(3)]  # 4-dim one-hot per topic
    frames = []
    ts = 0.0
    i = 0
    for b in bases:
        for _ in range(8):
            emb = (b + rng.normal(0, 0.01, 4)).astype(np.float32)
            frames.append(_af(i, ts, text="x", text_emb=emb))
            i += 1
            ts += 10.0
    meta = VideoMetadata(title="t", duration=240.0)

    chapters = build_chapters(frames, meta, breakpoint_threshold=0.5, min_chapter_duration=30.0)
    assert len(chapters) == 3
    assert [len(c.frames) for c in chapters] == [8, 8, 8]


def test_text_embeddings_preferred_over_image():
    rng = np.random.default_rng(1)
    # image embeddings are all identical (no signal); text has the real split
    img = np.ones(3, dtype=np.float32)
    frames = []
    ts = 0.0
    for topic in range(2):
        for _ in range(8):
            emb = np.eye(2)[topic].astype(np.float32) + rng.normal(0, 0.01, 2).astype(np.float32)
            frames.append(_af(len(frames), ts, text="x", text_emb=emb, img_emb=img))
            ts += 10.0
    meta = VideoMetadata(title="t", duration=160.0)
    chapters = build_chapters(frames, meta, breakpoint_threshold=0.5, min_chapter_duration=30.0)
    assert len(chapters) == 2


# ── edge cases ───────────────────────────────────────────────────────────────

def test_empty_frames():
    meta = VideoMetadata(title="t", duration=10.0)
    assert build_chapters([], meta) == []


def test_single_frame():
    meta = VideoMetadata(title="t", duration=10.0)
    chapters = build_chapters([_af(0, 0.0, text="only")], meta)
    assert len(chapters) == 1


def test_no_signal_single_chapter():
    frames = [_af(i, float(i * 10)) for i in range(5)]  # no text/embeddings
    meta = VideoMetadata(title="t", duration=50.0)
    chapters = build_chapters(frames, meta)
    assert len(chapters) == 1
    assert chapters[0].frames == frames


# ── helpers ──────────────────────────────────────────────────────────────────

def test_depth_scores_positive_at_valley():
    sims = np.array([0.9, 0.9, 0.1, 0.9, 0.9], dtype=np.float32)
    depths = _depth_scores(sims)
    assert depths[2] == np.max(depths)  # valley at the middle gap
    assert depths[0] == 0.0 and depths[-1] == 0.0


def test_lexical_vectors_unit_normalized():
    vecs = _lexical_vectors(["apple apple banana", "car engine wheel"])
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0)


def test_windowed_similarity_shape():
    vecs = np.eye(3, dtype=np.float32)
    sims = _windowed_similarity(vecs)
    assert sims.shape == (2,)

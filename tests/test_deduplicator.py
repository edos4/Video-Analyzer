"""Tests for frame deduplication (pHash + embedding similarity)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from video_analyzer.config import DeduplicationConfig
from video_analyzer.extraction.deduplicator import (
    _embedding_dedup_precomputed,
    _phash_dedup,
    deduplicate,
)
from video_analyzer.models import KeyFrame


def _jpeg(color, size=(32, 32)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _pattern_jpeg(seed: int, size=(32, 32)) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def _kf(idx, color) -> KeyFrame:
    return KeyFrame(frame_idx=idx, timestamp=float(idx), image=_jpeg(color))


def _kf_pattern(idx, seed) -> KeyFrame:
    return KeyFrame(frame_idx=idx, timestamp=float(idx), image=_pattern_jpeg(seed))


# ── pHash ────────────────────────────────────────────────────────────────────

def test_phash_drops_near_identical_frames():
    frames = [_kf_pattern(i, 0) for i in range(3)]  # identical patterns
    kept = _phash_dedup(frames, threshold=5)
    assert len(kept) == 1  # identical frames collapse to one


def test_phash_keeps_distinct_frames():
    frames = [_kf_pattern(i, i + 1) for i in range(3)]  # distinct noise patterns
    kept = _phash_dedup(frames, threshold=2)
    assert len(kept) == 3


# ── embedding dedup ──────────────────────────────────────────────────────────

def test_embedding_dedup_collapses_identical():
    frames = ["f0", "f1", "f2"]
    embs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    kept = _embedding_dedup_precomputed(frames, embs, threshold=0.95)
    assert kept == ["f0", "f2"]  # f1 identical to f0


def test_embedding_dedup_keeps_all_when_distinct():
    frames = ["a", "b"]
    embs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    kept = _embedding_dedup_precomputed(frames, embs, threshold=0.95)
    assert kept == ["a", "b"]


# ── orchestrator gating ──────────────────────────────────────────────────────

def test_deduplicate_empty_returns_empty():
    assert deduplicate([], DeduplicationConfig()) == []


def test_deduplicate_phash_only():
    cfg = DeduplicationConfig(phash=True, embedding_similarity=False)
    frames = [_kf(0, (10, 10, 10)) for _ in range(4)]
    result = deduplicate(frames, cfg)
    assert len(result) == 1


def test_deduplicate_skips_embedding_below_min_frames():
    cfg = DeduplicationConfig(phash=False, embedding_similarity=True, embedding_min_frames=100)
    frames = [_kf(i, (i * 10 % 255, 0, 0)) for i in range(5)]
    encoder = object()  # would fail if called
    result = deduplicate(frames, cfg, image_encoder=encoder)
    assert len(result) == 5  # gated out, encoder never invoked

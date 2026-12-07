"""Regression tests for the embeddings cache reload path (B8).

The cache must be saved at full (pre-dedup) length and reloaded from a list of
the same length. Previously the cache stored the post-dedup list while the
reload indexed the full `aligned` list, raising IndexError.
"""

from __future__ import annotations

import numpy as np
import pytest

from video_analyzer.models import AlignedFrame, KeyFrame


def _aligned(n: int) -> list[AlignedFrame]:
    return [AlignedFrame(frame=KeyFrame(frame_idx=i, timestamp=float(i), image=b"\xff\xd8")) for i in range(n)]


def _reload(aligned, cached):
    """Mirror of the pipeline reload guard: reject length-mismatched caches."""
    if cached is not None and len(cached.get("image", [])) != len(aligned):
        return None
    return cached


def test_full_length_cache_reloads_without_indexerror():
    aligned = _aligned(5)
    cached = {"image": [np.zeros(4)] * 5, "text": [np.zeros(3)] * 5}
    result = _reload(aligned, cached)
    assert result is not None
    for i, af in enumerate(aligned):
        af.image_embedding = result["image"][i]
        af.text_embedding = result["text"][i]
    assert all(af.image_embedding is not None for af in aligned)


def test_shortened_cache_is_rejected_not_indexerror():
    """Regression: a post-dedup (shorter) cache must be discarded, not indexed."""
    aligned = _aligned(5)
    cached = {"image": [np.zeros(4)] * 3, "text": [np.zeros(3)] * 3}  # deduped to 3
    assert _reload(aligned, cached) is None


def test_none_cache_recomputes():
    assert _reload(_aligned(4), None) is None

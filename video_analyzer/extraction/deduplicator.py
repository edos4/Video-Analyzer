"""Two-phase frame deduplication: pHash + optional embedding similarity."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from video_analyzer.models import KeyFrame

if TYPE_CHECKING:
    from video_analyzer.config import DeduplicationConfig


def _phash_dedup(frames: list[KeyFrame], threshold: int) -> list[KeyFrame]:
    """Drop frames whose pHash Hamming distance to the previous kept frame is below threshold."""
    import imagehash

    kept: list[KeyFrame] = []
    last_hash = None

    for frame in frames:
        pil = Image.open(io.BytesIO(frame.image))
        h = imagehash.phash(pil)
        if last_hash is None or (h - last_hash) >= threshold:
            kept.append(frame)
            last_hash = h

    return kept


def _embedding_dedup(
    frames: list[KeyFrame],
    threshold: float,
    encoder: "ImageEncoder",  # noqa: F821
) -> list[KeyFrame]:
    """Drop frames whose cosine similarity to any already-kept frame exceeds threshold."""
    images = [f.decoded_image for f in frames]
    embeddings = encoder.encode(images)
    return _embedding_dedup_precomputed(frames, embeddings, threshold)


def _embedding_dedup_precomputed(
    frames: list,
    embeddings: np.ndarray,
    threshold: float,
) -> list:
    """Drop frames (KeyFrame or AlignedFrame) by cosine similarity on pre-computed embeddings."""
    from video_analyzer.utils import normalize_embeddings
    embeddings_norm = normalize_embeddings(embeddings)

    n, d = embeddings_norm.shape
    kept_buf = np.empty((n, d), dtype=embeddings_norm.dtype)
    n_kept = 0
    kept_indices: list[int] = []

    for i, emb in enumerate(embeddings_norm):
        if n_kept == 0 or kept_buf[:n_kept].dot(emb).max() < threshold:
            kept_buf[n_kept] = emb
            n_kept += 1
            kept_indices.append(i)

    return [frames[i] for i in kept_indices]


def deduplicate(
    frames: list[KeyFrame],
    config: "DeduplicationConfig",
    image_encoder: "ImageEncoder | None" = None,  # noqa: F821
) -> list[KeyFrame]:
    """Run configured deduplication phases, return deduplicated frame list."""
    if not frames:
        return frames

    result = frames

    if config.phash:
        before = len(result)
        result = _phash_dedup(result, config.phash_threshold)
        print(f"  pHash dedup: {before} → {len(result)} frames")

    if (
        config.embedding_similarity
        and image_encoder is not None
        and len(result) >= config.embedding_min_frames
    ):
        before = len(result)
        result = _embedding_dedup(result, config.similarity_threshold, image_encoder)
        print(f"  Embedding dedup: {before} → {len(result)} frames")

    return result

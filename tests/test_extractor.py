"""Tests for frame extraction (E1: grab/retrieve + resize-before-encode)."""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from video_analyzer.extraction.extractor import (
    FixedIntervalExtractor,
    PixelDiffExtractor,
    _encode_bgr,
)
from video_analyzer.ingestion.loader import load_video


def _make_video(path, n_frames=10, w=160, h=90, fps=10):
    """Write a tiny synthetic video: frame i is a solid gray scaled by i."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for i in range(n_frames):
        val = int(20 + (i * 200) // max(1, n_frames - 1))
        frame = np.full((h, w, 3), val, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_encode_bgr_resizes_before_encode():
    bgr = np.zeros((360, 640, 3), dtype=np.uint8)
    jpeg = _encode_bgr(bgr, target_long_edge=160)
    img = Image.open(io.BytesIO(jpeg))
    assert max(img.size) == 160  # resized down before encoding


def test_encode_bgr_no_resize_when_none():
    bgr = np.zeros((90, 160, 3), dtype=np.uint8)
    jpeg = _encode_bgr(bgr, target_long_edge=None)
    img = Image.open(io.BytesIO(jpeg))
    assert max(img.size) == 160


def test_fixed_interval_uses_grab_and_resizes(tmp_path):
    video = tmp_path / "v.mp4"
    _make_video(video, n_frames=10, w=320, h=180)

    with load_video(video) as cap:
        frames = FixedIntervalExtractor(every_n_frames=3).extract(cap, target_long_edge=80)

    # frames at indices 0, 3, 6, 9
    assert [f.frame_idx for f in frames] == [0, 3, 6, 9]
    for f in frames:
        img = Image.open(io.BytesIO(f.image))
        assert max(img.size) == 80
        assert f.image[:2] == b"\xff\xd8"  # JPEG magic


def test_pixel_diff_extracts_and_resizes(tmp_path):
    video = tmp_path / "v.mp4"
    _make_video(video, n_frames=10, w=320, h=180)

    with load_video(video) as cap:
        frames = PixelDiffExtractor(threshold=0.001, min_interval_secs=0.2).extract(
            cap, target_long_edge=64
        )

    assert len(frames) >= 1
    img = Image.open(io.BytesIO(frames[0].image))
    assert max(img.size) == 64


def test_fixed_interval_every_n_one_keeps_all(tmp_path):
    video = tmp_path / "v.mp4"
    _make_video(video, n_frames=6)

    with load_video(video) as cap:
        frames = FixedIntervalExtractor(every_n_frames=1).extract(cap, target_long_edge=80)

    assert [f.frame_idx for f in frames] == [0, 1, 2, 3, 4, 5]

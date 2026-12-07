"""Tests for per-video download folders and URL normalization (B2/B7)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from video_analyzer.ingestion.downloader import _download_dir, download_youtube
from video_analyzer.utils import normalize_youtube_url, youtube_video_id


# ── URL normalization / id extraction ─────────────────────────────────────────

@pytest.mark.parametrize("url,expected", [
    ("https://youtu.be/gNMY4yD0jr8", "https://www.youtube.com/watch?v=gNMY4yD0jr8"),
    ("https://www.youtube.com/shorts/abc123XYZ_-", "https://www.youtube.com/watch?v=abc123XYZ_-"),
    ("https://www.youtube.com/embed/abc123XYZ_-", "https://www.youtube.com/watch?v=abc123XYZ_-"),
    ("https://www.youtube.com/live/abc123XYZ_-", "https://www.youtube.com/watch?v=abc123XYZ_-"),
])
def test_normalize_rewrites_to_watch(url, expected):
    assert normalize_youtube_url(url) == expected


@pytest.mark.parametrize("url,expected", [
    ("https://www.youtube.com/watch?v=gNMY4yD0jr8&list=x", "gNMY4yD0jr8"),
    ("https://youtu.be/gNMY4yD0jr8", "gNMY4yD0jr8"),
    ("https://www.youtube.com/shorts/abc123XYZ_-", "abc123XYZ_-"),
    ("https://www.youtube.com/embed/abc123XYZ_-", "abc123XYZ_-"),
    ("https://www.youtube.com/live/abc123XYZ_-", "abc123XYZ_-"),
    ("https://example.com/video.mp4", None),
])
def test_youtube_video_id(url, expected):
    assert youtube_video_id(url) == expected


# ── per-video download dirs ───────────────────────────────────────────────────

def test_download_dir_is_per_video(tmp_path):
    d1 = _download_dir("https://www.youtube.com/watch?v=AAAAAAAAAAA", tmp_path)
    d2 = _download_dir("https://www.youtube.com/watch?v=BBBBBBBBBBB", tmp_path)
    assert d1 != d2
    assert d1.name == "AAAAAAAAAAA"
    assert d2.name == "BBBBBBBBBBB"


def test_download_dir_stable_for_same_video(tmp_path):
    a = _download_dir("https://youtu.be/AAAAAAAAAAA", tmp_path)
    b = _download_dir("https://www.youtube.com/shorts/AAAAAAAAAAA", tmp_path)
    assert a == b  # same id from different URL shapes → same folder


def _write_fake_download(dl_dir: Path, video_id: str, title: str):
    """Simulate yt-dlp output: an info.json + an mp4 in the per-video folder."""
    dl_dir.mkdir(parents=True, exist_ok=True)
    (dl_dir / f"{title}.info.json").write_text(json.dumps({
        "id": video_id, "title": title, "duration": 42.0, "uploader": "U",
    }))
    (dl_dir / f"{title}.mp4").write_bytes(b"fake-video")


def test_two_videos_do_not_cross_contaminate(tmp_path):
    """Regression: second download must not reuse first video's metadata/file."""
    outputs = {
        "https://www.youtube.com/watch?v=AAAAAAAAAAA": ("AAAAAAAAAAA", "First Talk"),
        "https://www.youtube.com/watch?v=BBBBBBBBBBB": ("BBBBBBBBBBB", "Second Talk"),
    }

    def fake_run(cmd, check):
        url = cmd[-1]
        vid, title = outputs[url]
        # yt-dlp writes into the folder encoded in -o (…/<id>/%(title)s.%(ext)s)
        out_template = cmd[cmd.index("--output") + 1]
        dl_dir = Path(out_template).parent
        _write_fake_download(dl_dir, vid, title)

    with patch("video_analyzer.ingestion.downloader.subprocess.run", side_effect=fake_run):
        p1, m1 = download_youtube("https://www.youtube.com/watch?v=AAAAAAAAAAA", tmp_path)
        p2, m2 = download_youtube("https://www.youtube.com/watch?v=BBBBBBBBBBB", tmp_path)

    assert m1.title == "First Talk"
    assert m2.title == "Second Talk"
    assert m1.video_id == "AAAAAAAAAAA"
    assert m2.video_id == "BBBBBBBBBBB"
    assert p1.parent != p2.parent
    assert p1.read_bytes() == b"fake-video"
    assert p2.read_bytes() == b"fake-video"

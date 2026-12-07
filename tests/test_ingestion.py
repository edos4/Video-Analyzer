"""Tests for local video loading and yt-dlp sidecar reuse."""

import json
from types import SimpleNamespace

from video_analyzer.ingestion.loader import find_info_json, metadata_from_local


def _fake_cap(duration: float = 12.5):
    return SimpleNamespace(duration=duration)


def test_find_info_json_present(tmp_path):
    video = tmp_path / "talk.mp4"
    info = tmp_path / "talk.info.json"
    info.write_text("{}")
    assert find_info_json(video) == info


def test_find_info_json_absent(tmp_path):
    assert find_info_json(tmp_path / "talk.mp4") is None


def test_metadata_from_local_uses_sidecar(tmp_path):
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"fake video bytes")
    (tmp_path / "talk.info.json").write_text(json.dumps({
        "title": "My Talk",
        "duration": 3600,
        "uploader": "Alice",
        "upload_date": "20240102",
        "webpage_url": "https://www.youtube.com/watch?v=abc123",
        "chapters": [{"start_time": 0, "end_time": 60, "title": "Intro"}],
    }))

    md = metadata_from_local(video, _fake_cap())

    assert md.title == "My Talk"
    assert md.duration == 3600
    assert md.uploader == "Alice"
    assert md.upload_date == "20240102"
    assert md.source_url == "https://www.youtube.com/watch?v=abc123"
    assert md.native_chapters[0]["title"] == "Intro"


def test_metadata_from_local_sidecar_duration_fallback(tmp_path):
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"fake video bytes")
    (tmp_path / "talk.info.json").write_text(json.dumps({"title": "No Duration"}))

    md = metadata_from_local(video, _fake_cap(duration=8.0))

    assert md.duration == 8.0


def test_metadata_from_local_without_sidecar(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake video bytes")

    md = metadata_from_local(video, _fake_cap(duration=5.0))

    assert md.title.startswith("clip_")
    assert md.duration == 5.0
    assert md.source_url == str(video)

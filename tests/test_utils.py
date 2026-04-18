"""Unit tests for utils.py."""

import pytest
from video_analyzer.utils import (
    normalize_youtube_url,
    sanitize_title,
    get_processing_resolution,
    is_youtube_url,
)


def test_normalize_strips_playlist():
    url = "https://www.youtube.com/watch?v=gNMY4yD0jr8&list=PLxxx&index=3"
    assert normalize_youtube_url(url) == "https://www.youtube.com/watch?v=gNMY4yD0jr8"


def test_normalize_keeps_timestamp():
    url = "https://www.youtube.com/watch?v=abc123&t=42&list=PLxxx"
    result = normalize_youtube_url(url)
    assert "v=abc123" in result
    assert "t=42" in result
    assert "list=" not in result


def test_normalize_youtu_be():
    url = "https://youtu.be/gNMY4yD0jr8?list=PLxxx"
    result = normalize_youtube_url(url)
    assert "v=gNMY4yD0jr8" in result
    assert "list=" not in result


def test_normalize_non_youtube():
    url = "https://example.com/video.mp4"
    assert normalize_youtube_url(url) == url


def test_is_youtube_url():
    assert is_youtube_url("https://www.youtube.com/watch?v=abc")
    assert is_youtube_url("https://youtu.be/abc")
    assert not is_youtube_url("https://vimeo.com/123")


def test_sanitize_title():
    assert sanitize_title("Hello, World! 2024") == "Hello_World_2024"
    assert sanitize_title("a" * 100)[:80] == "a" * 80
    assert sanitize_title("") == "video"


def test_processing_resolution_short():
    # < 1h → 1080p, but capped at source
    assert get_processing_resolution(1800, 1920) == 1920
    assert get_processing_resolution(1800, 720) == 720  # never upscale


def test_processing_resolution_long():
    # >= 1h → 720p
    assert get_processing_resolution(3600, 1920) == 1280
    assert get_processing_resolution(7200, 480) == 480  # source smaller

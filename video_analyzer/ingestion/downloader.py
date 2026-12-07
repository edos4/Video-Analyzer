"""YouTube download via yt-dlp — best quality video + audio + metadata."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from video_analyzer.models import VideoMetadata
from video_analyzer.utils import normalize_youtube_url, youtube_video_id

_VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm", ".avi")


def _download_dir(url: str, output_dir: Path) -> Path:
    """Return a per-video subfolder so concurrent/sequential downloads never mix.

    Keyed by the YouTube video id when available, otherwise a short hash of
    the URL. A shared directory would let one video's info JSON / mp4 be
    picked up by a later download (wrong metadata, wrong video).
    """
    vid = youtube_video_id(url)
    key = vid or hashlib.sha256(url.encode()).hexdigest()[:16]
    return output_dir / key


def download_youtube(url: str, output_dir: Path) -> tuple[Path, VideoMetadata]:
    """Download a YouTube video and return (local_video_path, metadata).

    Uses yt-dlp with best quality video+audio. Metadata is written as a JSON
    sidecar (--write-info-json) during the same download pass — one network
    round-trip. Each video downloads into its own subfolder so a second video
    never reuses the first one's files.
    """
    url = normalize_youtube_url(url)
    dl_dir = _download_dir(url, output_dir)
    dl_dir.mkdir(parents=True, exist_ok=True)

    output_template = str(dl_dir / "%(title)s.%(ext)s")

    subprocess.run(
        [
            "yt-dlp",
            "--no-playlist",
            "--format", "bestvideo+bestaudio/best",
            "--merge-output-format", "mp4",
            "--write-info-json",
            "--output", output_template,
            url,
        ],
        check=True,
    )

    # Find the info JSON sidecar written by yt-dlp in this video's folder
    info_files = list(dl_dir.glob("*.info.json"))
    if not info_files:
        raise FileNotFoundError(f"yt-dlp finished but no .info.json found in {dl_dir}")
    with open(info_files[0], encoding="utf-8") as f:
        meta = json.load(f)

    title: str = meta.get("title", "video")
    duration: float = float(meta.get("duration") or 0)
    uploader: str | None = meta.get("uploader")
    upload_date: str | None = meta.get("upload_date")
    native_chapters: list[dict] = meta.get("chapters") or []

    video_metadata = VideoMetadata(
        title=title,
        duration=duration,
        uploader=uploader,
        upload_date=upload_date,
        source_url=url,
        native_chapters=native_chapters,
        video_id=youtube_video_id(url),
    )

    # Find the downloaded video file (prefer mp4)
    candidates = [p for p in dl_dir.iterdir() if p.suffix.lower() in _VIDEO_SUFFIXES]
    if not candidates:
        raise FileNotFoundError(f"yt-dlp finished but no video file found in {dl_dir}")

    video_path = next((p for p in candidates if p.suffix == ".mp4"), candidates[0])
    return video_path, video_metadata

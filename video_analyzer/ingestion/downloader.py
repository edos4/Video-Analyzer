"""YouTube download via yt-dlp — best quality video + audio + metadata."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from video_analyzer.models import VideoMetadata
from video_analyzer.utils import normalize_youtube_url, sanitize_title


def download_youtube(url: str, output_dir: Path) -> tuple[Path, VideoMetadata]:
    """Download a YouTube video and return (local_video_path, metadata).

    Uses yt-dlp with best quality video+audio. Metadata is written as a JSON
    sidecar (--write-info-json) during the same download pass — one network round-trip.
    """
    url = normalize_youtube_url(url)
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_title_placeholder = "%(title)s"
    output_template = str(output_dir / "%(title)s.%(ext)s")
    info_template = str(output_dir / "%(title)s.info.json")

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

    # Find the info JSON sidecar written by yt-dlp
    info_files = list(output_dir.glob("*.info.json"))
    if not info_files:
        raise FileNotFoundError(f"yt-dlp finished but no .info.json found in {output_dir}")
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
    )

    # Find the downloaded video file (prefer mp4)
    candidates = [p for p in output_dir.iterdir() if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".avi")]
    if not candidates:
        raise FileNotFoundError(f"yt-dlp finished but no video file found in {output_dir}")

    video_path = next((p for p in candidates if p.suffix == ".mp4"), candidates[0])
    return video_path, video_metadata

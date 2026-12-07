"""Load a local video file via OpenCV and extract basic metadata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2

from video_analyzer.models import VideoMetadata
from video_analyzer.utils import youtube_video_id


@dataclass
class VideoCapture:
    """Thin wrapper around cv2.VideoCapture with convenience properties."""
    path: Path
    _cap: cv2.VideoCapture

    @classmethod
    def open(cls, path: Path) -> "VideoCapture":
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise OSError(f"Cannot open video file: {path}")
        return cls(path=path, _cap=cap)

    @property
    def fps(self) -> float:
        return self._cap.get(cv2.CAP_PROP_FPS) or 25.0

    @property
    def frame_count(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def long_edge(self) -> int:
        return max(self.width, self.height)

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> "VideoCapture":
        return self

    def __exit__(self, *_) -> None:
        self.release()


def load_video(path: Path) -> VideoCapture:
    """Open a video file and return a VideoCapture wrapper."""
    return VideoCapture.open(path)


def find_info_json(path: Path) -> Path | None:
    """Return the yt-dlp `.info.json` sidecar next to a video, if present."""
    candidate = path.with_suffix(".info.json")
    return candidate if candidate.exists() else None


def metadata_from_local(path: Path, cap: VideoCapture) -> VideoMetadata:
    """Build VideoMetadata from a local video file.

    If the file was downloaded with yt-dlp (e.g. an already-downloaded video in
    the tool's `.dl_cache`), a sibling `<stem>.info.json` is reused so the real
    title, duration, uploader, chapters, and source URL are preserved — which
    lets the YouTube captions provider run instead of falling back to Whisper.
    """
    info_path = find_info_json(path)
    if info_path is not None:
        with open(info_path, encoding="utf-8") as f:
            info = json.load(f)
        source_url = info.get("webpage_url") or info.get("original_url")
        return VideoMetadata(
            title=info.get("title") or path.stem,
            duration=float(info.get("duration") or cap.duration),
            uploader=info.get("uploader"),
            upload_date=info.get("upload_date"),
            source_url=source_url,
            native_chapters=info.get("chapters") or [],
            video_id=info.get("id") or youtube_video_id(source_url or ""),
        )

    import hashlib
    stat = path.stat()
    fingerprint = hashlib.sha256(f"{stat.st_size}_{stat.st_mtime_ns}".encode()).hexdigest()[:8]
    title = f"{path.stem}_{fingerprint}"
    return VideoMetadata(
        title=title,
        duration=cap.duration,
        source_url=str(path),
        video_id=f"file_{fingerprint}",
    )

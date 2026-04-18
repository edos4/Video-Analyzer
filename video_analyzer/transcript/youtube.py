"""YouTube captions provider via youtube-transcript-api."""

from __future__ import annotations

from pathlib import Path

from video_analyzer.models import TranscriptSegment
from video_analyzer.transcript.base import TranscriptProvider
from video_analyzer.utils import is_youtube_url


class YouTubeCaptionsProvider(TranscriptProvider):
    def transcribe(self, video_path: Path, url: str | None = None) -> list[TranscriptSegment]:
        if not url or not is_youtube_url(url):
            raise ValueError("YouTubeCaptionsProvider requires a YouTube URL")

        from youtube_transcript_api import YouTubeTranscriptApi
        from urllib.parse import parse_qs, urlparse

        parsed = urlparse(url)
        qs = parse_qs(parsed.query)
        video_id = qs.get("v", [None])[0]
        if not video_id:
            raise ValueError(f"Cannot extract video ID from URL: {url}")

        # Support both old static API (< 0.6) and new instance API (>= 0.6)
        try:
            api = YouTubeTranscriptApi()
            fetched = api.fetch(video_id)
            entries = list(fetched)
        except (TypeError, AttributeError):
            entries = YouTubeTranscriptApi.get_transcript(video_id)  # type: ignore[attr-defined]

        return [
            TranscriptSegment(
                text=str(entry.get("text", "") if isinstance(entry, dict) else entry.text).strip(),
                start=float(entry.get("start", 0) if isinstance(entry, dict) else entry.start),
                end=float(
                    (entry.get("start", 0) + entry.get("duration", 0))
                    if isinstance(entry, dict)
                    else (entry.start + entry.duration)
                ),
            )
            for entry in entries
            if str(entry.get("text", "") if isinstance(entry, dict) else entry.text).strip()
        ]

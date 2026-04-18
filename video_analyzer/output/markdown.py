"""Markdown report writer."""

from __future__ import annotations

from pathlib import Path

from video_analyzer.models import Chapter, VideoMetadata
from video_analyzer.output.base import OutputWriter
from video_analyzer.output.utils import frame_filename, safe_chapter_title, save_frame, ts
from video_analyzer.summarizer.map_reduce import ChapterSummary


class MarkdownWriter(OutputWriter):
    def write(
        self,
        chapters: list[Chapter],
        chapter_summaries: list[ChapterSummary],
        final_summary: str,
        metadata: VideoMetadata,
        output_path: Path,
        warnings: list[str] | None = None,
    ) -> Path:
        output_path.mkdir(parents=True, exist_ok=True)
        frames_dir = output_path / "frames"

        lines: list[str] = []

        # Header
        lines += [
            f"# {metadata.title}",
            "",
            f"**Duration:** {ts(metadata.duration)}  ",
        ]
        if metadata.uploader:
            lines.append(f"**Uploader:** {metadata.uploader}  ")
        if metadata.upload_date:
            lines.append(f"**Date:** {metadata.upload_date}  ")
        if metadata.source_url:
            lines.append(f"**URL:** {metadata.source_url}  ")
        lines += ["", "---", ""]

        # Summary
        lines += ["## Summary", "", final_summary, "", "---", ""]

        # TOC
        lines.append("## Contents")
        lines.append("")
        for i, cs in enumerate(chapter_summaries, 1):
            title = cs.title or f"Chapter {i}"
            anchor = title.lower().replace(" ", "-").replace("/", "")
            lines.append(f"{i}. [{ts(cs.start_time)} — {title}](#{anchor})")
        lines += ["", "---", ""]

        # Chapters
        for i, chapter in enumerate(chapters, 1):
            cs = chapter_summaries[i - 1] if i - 1 < len(chapter_summaries) else None
            title = chapter.title or (cs.title if cs else None) or f"Chapter {i}"
            lines += [
                f"## {title}",
                "",
                f"*{ts(chapter.start_time)} – {ts(chapter.end_time)}*",
                "",
            ]

            if cs:
                lines += [cs.summary, ""]

            ch_dir = frames_dir / f"ch{i:02d}_{safe_chapter_title(title, i)}"

            for af in chapter.frames:
                frame = af.frame
                frame_path = ch_dir / frame_filename(frame)
                save_frame(frame.image, frame_path)
                rel = frame_path.relative_to(output_path)
                lines.append(f"![{ts(frame.timestamp)}]({rel})")

                if frame.description:
                    lines += ["", f"> {frame.description}", ""]

                if af.segments:
                    transcript = " ".join(s.text for s in af.segments)
                    lines += ["", f"*{transcript}*", ""]

            lines += ["", "---", ""]

        # Warnings
        if warnings:
            lines += ["## Warnings", ""]
            for w in warnings:
                lines.append(f"- {w}")
            lines.append("")

        report_path = output_path / "report.md"
        report_path.write_text("\n".join(lines), encoding="utf-8")
        return report_path

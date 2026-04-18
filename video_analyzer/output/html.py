"""HTML report writer using Jinja2 template."""

from __future__ import annotations

from pathlib import Path

from video_analyzer.models import Chapter, VideoMetadata
from video_analyzer.output.base import OutputWriter
from video_analyzer.output.utils import frame_filename, image_to_b64, safe_chapter_title, save_frame, ts
from video_analyzer.summarizer.map_reduce import ChapterSummary


class HTMLWriter(OutputWriter):
    def __init__(self, images: str = "files"):
        self.images = images

    def write(
        self,
        chapters: list[Chapter],
        chapter_summaries: list[ChapterSummary],
        final_summary: str,
        metadata: VideoMetadata,
        output_path: Path,
        warnings: list[str] | None = None,
    ) -> Path:
        from jinja2 import Environment, FileSystemLoader

        output_path.mkdir(parents=True, exist_ok=True)
        frames_dir = output_path / "frames"

        # Save frame files if not inline
        # Pre-compute per-chapter directory paths used both for file saving and template rendering
        ch_dirs = [
            frames_dir / f"ch{i:02d}_{safe_chapter_title(ch.title, i)}"
            for i, ch in enumerate(chapters, 1)
        ]

        if self.images == "files":
            for ch_dir, chapter in zip(ch_dirs, chapters):
                for af in chapter.frames:
                    save_frame(af.frame.image, ch_dir / frame_filename(af.frame))

        templates_dir = Path(__file__).parent / "templates"
        env = Environment(loader=FileSystemLoader(str(templates_dir)), autoescape=False)

        env.globals["duration_fmt"] = ts

        def frame_path_filter(frame, chapter_idx, frame_loop_idx):
            ch_dir = ch_dirs[chapter_idx - 1]
            return str((ch_dir / frame_filename(frame)).relative_to(output_path))

        env.filters["frame_path"] = frame_path_filter
        env.filters["to_b64"] = image_to_b64

        template = env.get_template("report.html.j2")

        html = template.render(
            metadata=metadata,
            final_summary=final_summary,
            chapter_summaries=chapter_summaries,
            chapters_with_summaries=list(zip(chapters, chapter_summaries)),
            images=self.images,
            warnings=warnings or [],
        )

        out_path = output_path / "report.html"
        out_path.write_text(html, encoding="utf-8")
        return out_path

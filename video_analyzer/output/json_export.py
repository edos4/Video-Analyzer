"""JSON export of full pipeline output."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from video_analyzer.models import Chapter, VideoMetadata
from video_analyzer.output.base import OutputWriter
from video_analyzer.output.utils import image_to_b64
from video_analyzer.summarizer.map_reduce import ChapterSummary


class _Encoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return dataclasses.asdict(obj)
        return super().default(obj)


class JSONWriter(OutputWriter):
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

        doc = {
            "metadata": dataclasses.asdict(metadata),
            "final_summary": final_summary,
            "warnings": warnings or [],
            "chapters": [],
        }

        for i, (chapter, cs) in enumerate(zip(chapters, chapter_summaries)):
            ch_doc = {
                "title": chapter.title,
                "start_time": chapter.start_time,
                "end_time": chapter.end_time,
                "summary": cs.summary,
                "frames": [],
            }
            for af in chapter.frames:
                frame_doc = {
                    "frame_idx": af.frame.frame_idx,
                    "timestamp": af.frame.timestamp,
                    "image_b64": image_to_b64(af.frame.image),
                    "description": af.frame.description,
                    "segments": [dataclasses.asdict(s) for s in af.segments],
                    "image_embedding": af.image_embedding.tolist() if af.image_embedding is not None else None,
                    "text_embedding": af.text_embedding.tolist() if af.text_embedding is not None else None,
                }
                ch_doc["frames"].append(frame_doc)
            doc["chapters"].append(ch_doc)

        out_path = output_path / "pipeline.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, cls=_Encoder, ensure_ascii=False, indent=2)
        return out_path

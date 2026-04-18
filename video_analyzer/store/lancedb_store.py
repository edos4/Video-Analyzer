"""LanceDB multimodal store for aligned frames."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from video_analyzer.models import AlignedFrame


def _image_to_jpeg_bytes(image: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class LanceDBStore:
    """Stores AlignedFrames in a LanceDB table for semantic search."""

    def __init__(self, store_path: Path):
        self.store_path = store_path
        self._db = None
        self._table = None

    def _open(self) -> None:
        if self._db is not None:
            return
        import lancedb
        self._db = lancedb.connect(str(self.store_path))

    def upsert(self, frames: list["AlignedFrame"], video_title: str) -> None:
        """Insert or replace all frames for a video."""
        self._open()
        import pyarrow as pa

        rows = []
        for af in frames:
            img_b64 = base64.standard_b64encode(_image_to_jpeg_bytes(af.frame.image)).decode()
            transcript = " ".join(s.text for s in af.segments)
            rows.append({
                "video_title": video_title,
                "frame_idx": af.frame.frame_idx,
                "timestamp": float(af.frame.timestamp),
                "image_b64": img_b64,
                "description": af.frame.description or "",
                "transcript": transcript,
                "image_embedding": af.image_embedding.tolist() if af.image_embedding is not None else None,
                "text_embedding": af.text_embedding.tolist() if af.text_embedding is not None else None,
            })

        if not rows:
            return

        # Infer vector dimensions from first non-null embedding
        img_dim = next((len(r["image_embedding"]) for r in rows if r["image_embedding"] is not None), None)
        txt_dim = next((len(r["text_embedding"]) for r in rows if r["text_embedding"] is not None), None)

        # Fill None embeddings with zeros so LanceDB can store them
        for r in rows:
            if img_dim and r["image_embedding"] is None:
                r["image_embedding"] = [0.0] * img_dim
            if txt_dim and r["text_embedding"] is None:
                r["text_embedding"] = [0.0] * txt_dim

        if "frames" in self._db.table_names():
            self._table = self._db.open_table("frames")
            # Delete existing rows for this video before re-inserting
            self._table.delete(f"video_title = '{video_title}'")
            self._table.add(rows)
        else:
            self._table = self._db.create_table("frames", data=rows)

    def _get_table(self):
        self._open()
        if self._table is None:
            if "frames" not in self._db.table_names():
                raise RuntimeError("Store is empty — run the pipeline first to populate it.")
            self._table = self._db.open_table("frames")
        return self._table

    def query_by_text_embedding(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict]:
        """Return top_k rows by cosine similarity on text_embedding."""
        table = self._get_table()
        results = (
            table.search(query_embedding.tolist(), vector_column_name="text_embedding")
            .limit(top_k)
            .to_list()
        )
        return results

    def query_by_image_embedding(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict]:
        """Return top_k rows by cosine similarity on image_embedding."""
        table = self._get_table()
        results = (
            table.search(query_embedding.tolist(), vector_column_name="image_embedding")
            .limit(top_k)
            .to_list()
        )
        return results

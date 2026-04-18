"""Semantic retriever: embed query → cosine search → expand with adjacent frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from video_analyzer.store.lancedb_store import LanceDBStore


@dataclass
class RetrievalResult:
    frame_idx: int
    timestamp: float
    video_title: str
    description: str
    transcript: str
    image_b64: str
    score: float  # cosine similarity (higher = more similar)


class Retriever:
    """Text-query semantic search over a LanceDB store."""

    def __init__(self, store_path: Path, context_window: int = 2):
        self._store = LanceDBStore(store_path)
        self.context_window = context_window

    def query(self, text: str, top_k: int = 5) -> list[RetrievalResult]:
        """Embed query text with BGE-M3 and return top_k matching frames."""
        from FlagEmbedding import BGEM3FlagModel
        model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
        result = model.encode([text], return_dense=True)
        query_emb = result["dense_vecs"][0].astype(np.float32)

        rows = self._store.query_by_text_embedding(query_emb, top_k=top_k)
        return [
            RetrievalResult(
                frame_idx=r["frame_idx"],
                timestamp=r["timestamp"],
                video_title=r["video_title"],
                description=r["description"],
                transcript=r["transcript"],
                image_b64=r["image_b64"],
                score=1.0 - r.get("_distance", 0.0),
            )
            for r in rows
        ]

    def query_with_context(self, text: str, top_k: int = 5) -> list[list[RetrievalResult]]:
        """Like query(), but each result is expanded to include ±context_window adjacent frames."""
        matches = self.query(text, top_k=top_k)
        if not matches or self.context_window == 0:
            return [[m] for m in matches]

        # Fetch all frames for the video so we can expand adjacency
        table = self._store._get_table()
        if not matches:
            return []
        video_title = matches[0].video_title
        all_rows = table.search([0.0] * 1, vector_column_name="text_embedding").limit(100_000).to_list()
        all_rows = sorted(
            (r for r in all_rows if r["video_title"] == video_title),
            key=lambda r: r["frame_idx"],
        )
        idx_map = {r["frame_idx"]: i for i, r in enumerate(all_rows)}

        groups: list[list[RetrievalResult]] = []
        for match in matches:
            center = idx_map.get(match.frame_idx)
            if center is None:
                groups.append([match])
                continue
            lo = max(0, center - self.context_window)
            hi = min(len(all_rows) - 1, center + self.context_window)
            group = []
            for r in all_rows[lo:hi + 1]:
                group.append(RetrievalResult(
                    frame_idx=r["frame_idx"],
                    timestamp=r["timestamp"],
                    video_title=r["video_title"],
                    description=r["description"],
                    transcript=r["transcript"],
                    image_b64=r["image_b64"],
                    score=match.score if r["frame_idx"] == match.frame_idx else 0.0,
                ))
            groups.append(group)

        return groups

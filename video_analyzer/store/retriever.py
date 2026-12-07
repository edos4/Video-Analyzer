"""Semantic retriever: embed query → cosine search → expand with adjacent frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from video_analyzer.store.lancedb_store import LanceDBStore

if TYPE_CHECKING:
    from video_analyzer.summarizer.base import LLM

# Module-level model cache: loading BGE-M3 / SigLIP takes seconds and hundreds
# of MB, so keep one instance per process instead of rebuilding per query.
_TEXT_MODEL = None
_IMAGE_MODEL = None


def _get_text_model():
    global _TEXT_MODEL
    if _TEXT_MODEL is None:
        from FlagEmbedding import BGEM3FlagModel
        _TEXT_MODEL = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    return _TEXT_MODEL


def _get_image_model():
    global _IMAGE_MODEL
    if _IMAGE_MODEL is None:
        from video_analyzer.embeddings.image import SigLIP2Encoder
        _IMAGE_MODEL = SigLIP2Encoder()
    return _IMAGE_MODEL


def embed_query(text: str) -> np.ndarray:
    """Embed a query string with BGE-M3 (reuses a cached model)."""
    model = _get_text_model()
    result = model.encode([text], return_dense=True)
    return result["dense_vecs"][0].astype(np.float32)


def embed_query_image(text: str) -> np.ndarray:
    """Embed a query into the image space (SigLIP text tower) for text→image search."""
    model = _get_image_model()
    return model.encode_text([text])[0].astype(np.float32)


@dataclass
class RetrievalResult:
    frame_idx: int
    timestamp: float
    video_id: str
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

    def _row_to_result(self, r: dict, score: float) -> RetrievalResult:
        return RetrievalResult(
            frame_idx=r["frame_idx"],
            timestamp=r["timestamp"],
            video_id=r.get("video_id", ""),
            video_title=r["video_title"],
            description=r["description"],
            transcript=r["transcript"],
            image_b64=r["image_b64"],
            score=score,
        )

    def query(self, text: str, top_k: int = 5, search_images: bool = True) -> list[RetrievalResult]:
        """Embed the query and return top_k matches across text and image vectors.

        Text embeddings match spoken/written content (transcript + descriptions);
        image embeddings match visual content (e.g. "show me the architecture
        diagram"). Both are merged by score, then de-duplicated by frame.
        """
        query_emb = embed_query(text)
        rows = self._store.query_by_text_embedding(query_emb, top_k=top_k)

        if search_images:
            try:
                img_emb = embed_query_image(text)
                img_rows = self._store.query_by_image_embedding(img_emb, top_k=top_k)
            except Exception:
                img_rows = []
            rows = _merge_rows(rows, img_rows)

        return [
            self._row_to_result(r, 1.0 - r.get("_distance", 0.0))
            for r in rows[:top_k]
        ]

    def query_with_context(self, text: str, top_k: int = 5) -> list[list[RetrievalResult]]:
        """Like query(), but each result is expanded to include ±context_window adjacent frames."""
        matches = self.query(text, top_k=top_k)
        if not matches or self.context_window == 0:
            return [[m] for m in matches]

        # Expand within the matched video only. Key on video_id (not title):
        # two videos can share a title, and we must not mix their frames.
        video_id = matches[0].video_id
        all_rows = sorted(
            (r for r in self._store.all_rows() if r.get("video_id", "") == video_id),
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
            group = [
                self._row_to_result(
                    r,
                    match.score if r["frame_idx"] == match.frame_idx else 0.0,
                )
                for r in all_rows[lo:hi + 1]
            ]
            groups.append(group)

        return groups

    def answer(
        self,
        question: str,
        llm: "LLM",
        top_k: int = 5,
        context_window: int | None = None,
    ) -> tuple[str, list[list[RetrievalResult]]]:
        """Retrieve relevant frames and have the LLM answer the question.

        Returns (answer_text, context_groups). This turns `query` into actual
        Q&A instead of a bare list of matching frames.
        """
        cw = self.context_window if context_window is None else context_window
        if cw == 0:
            matches = [[m] for m in self.query(question, top_k=top_k)]
        else:
            matches = self.query_with_context(question, top_k=top_k)

        if not matches:
            return "No relevant frames found.", []

        blocks: list[str] = []
        for group in matches:
            for r in group:
                parts = [f"[{r.video_title} @ {r.timestamp:.1f}s]"]
                if r.description:
                    parts.append(f"Visual: {r.description}")
                if r.transcript:
                    parts.append(f"Transcript: {r.transcript}")
                blocks.append("\n".join(parts))

        prompt = (
            "Answer the question using only the video excerpts below. "
            "Cite timestamps where useful. If the excerpts don't contain the "
            "answer, say so.\n\n"
            f"Question: {question}\n\n"
            "Excerpts:\n" + "\n\n".join(blocks)
        )
        return llm.complete(prompt), matches


def _merge_rows(text_rows: list[dict], image_rows: list[dict]) -> list[dict]:
    """Merge two ranked result lists by distance, keeping the best per frame."""
    best: dict[tuple, dict] = {}

    def key(r: dict) -> tuple:
        # video_id uniquely identifies a video; fall back to title for rows
        # written by older stores that predate the video_id column.
        vid = r.get("video_id") or r.get("video_title", "")
        return (vid, r["frame_idx"])

    for r in text_rows + image_rows:
        k = key(r)
        # Lower _distance is better; keep the best-scoring copy of each frame.
        if k not in best or r.get("_distance", 1.0) < best[k].get("_distance", 1.0):
            best[k] = r

    return sorted(best.values(), key=lambda r: r.get("_distance", 1.0))

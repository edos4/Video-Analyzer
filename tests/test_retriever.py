"""Tests for the retriever: model caching, dual search, context, and answer (E3)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import video_analyzer.store.retriever as R


def _row(frame_idx, ts, title="V", dist=0.1, desc="d", tr="t", video_id=None):
    return {
        "frame_idx": frame_idx, "timestamp": ts, "video_title": title,
        "video_id": video_id if video_id is not None else title,
        "description": desc, "transcript": tr, "image_b64": "",
        "_distance": dist,
    }


class _FakeStore:
    def __init__(self, text_rows, image_rows=None, all_rows=None):
        self._text = text_rows
        self._image = image_rows or []
        self._all = all_rows if all_rows is not None else text_rows

    def query_by_text_embedding(self, emb, top_k=5):
        return list(self._text)[:top_k]

    def query_by_image_embedding(self, emb, top_k=5):
        return list(self._image)[:top_k]

    def all_rows(self):
        return list(self._all)


@pytest.fixture(autouse=True)
def _reset_models():
    R._TEXT_MODEL = None
    R._IMAGE_MODEL = None
    yield
    R._TEXT_MODEL = None
    R._IMAGE_MODEL = None


def test_embed_query_caches_model():
    """Regression (E3): the model must load once, not per query."""
    import sys
    import types

    fake = MagicMock()
    fake.encode.return_value = {"dense_vecs": np.array([[1.0, 0.0]], dtype=np.float32)}
    factory = MagicMock(return_value=fake)

    fake_mod = types.ModuleType("FlagEmbedding")
    fake_mod.BGEM3FlagModel = factory

    with patch.dict(sys.modules, {"FlagEmbedding": fake_mod}):
        R.embed_query("a")
        R.embed_query("b")

    assert factory.call_count == 1  # constructed once, reused


def test_image_model_cached():
    fake = MagicMock()
    fake.encode_text.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
    with patch("video_analyzer.embeddings.image.SigLIP2Encoder", return_value=fake) as f:
        R.embed_query_image("a")
        R.embed_query_image("b")
    assert f.call_count == 1


def test_query_merges_text_and_image_results():
    store = _FakeStore(
        text_rows=[_row(0, 0.0, dist=0.1), _row(1, 5.0, dist=0.5)],
        image_rows=[_row(2, 10.0, dist=0.05)],  # best (image)
    )
    retriever = R.Retriever.__new__(R.Retriever)
    retriever._store = store
    retriever.context_window = 2

    with patch.object(R, "embed_query", return_value=np.array([1.0, 0.0], np.float32)), \
         patch.object(R, "embed_query_image", return_value=np.array([1.0, 0.0], np.float32)):
        results = retriever.query("diagram", top_k=5)

    frames = [r.frame_idx for r in results]
    assert frames[0] == 2  # image match ranked first (smallest distance)
    assert set(frames) == {0, 1, 2}


def test_query_dedups_same_frame_from_both_indices():
    store = _FakeStore(
        text_rows=[_row(0, 0.0, dist=0.3)],
        image_rows=[_row(0, 0.0, dist=0.1)],  # same frame, better dist via image
    )
    retriever = R.Retriever.__new__(R.Retriever)
    retriever._store = store
    retriever.context_window = 2

    with patch.object(R, "embed_query", return_value=np.array([1.0], np.float32)), \
         patch.object(R, "embed_query_image", return_value=np.array([1.0], np.float32)):
        results = retriever.query("x", top_k=5)

    assert len(results) == 1
    assert results[0].score == pytest.approx(0.9)  # 1 - 0.1


def test_query_images_optional():
    store = _FakeStore(text_rows=[_row(0, 0.0)])
    retriever = R.Retriever.__new__(R.Retriever)
    retriever._store = store
    retriever.context_window = 2
    with patch.object(R, "embed_query", return_value=np.array([1.0], np.float32)), \
         patch.object(R, "embed_query_image", side_effect=AssertionError("should not call")):
        results = retriever.query("x", top_k=5, search_images=False)
    assert len(results) == 1


def test_query_with_context_uses_real_rows_not_dummy_vector():
    """Regression (E3): context fetch must not search a 1-dim dummy vector against
    a 1024-dim column. It now reads all_rows directly."""
    all_rows = [_row(i, float(i * 5), dist=0.0) for i in range(5)]
    store = _FakeStore(text_rows=[_row(2, 10.0, dist=0.0)], all_rows=all_rows)
    retriever = R.Retriever.__new__(R.Retriever)
    retriever._store = store
    retriever.context_window = 1

    with patch.object(R, "embed_query", return_value=np.array([1.0], np.float32)), \
         patch.object(R, "embed_query_image", return_value=np.array([1.0], np.float32)):
        groups = retriever.query_with_context("x", top_k=1)

    assert len(groups) == 1
    frames = [r.frame_idx for r in groups[0]]
    assert frames == [1, 2, 3]  # ±1 around frame 2


def test_query_with_context_does_not_mix_same_title_videos():
    """Regression: context expansion keys on video_id, so two videos sharing a
    title don't leak each other's frames into the context window."""
    all_rows = [
        _row(0, 0.0, title="Same", video_id="vidA", dist=0.0),
        _row(1, 5.0, title="Same", video_id="vidA", dist=1.0),
        _row(0, 0.0, title="Same", video_id="vidB", dist=1.0),
        _row(1, 5.0, title="Same", video_id="vidB", dist=1.0),
    ]
    store = _FakeStore(text_rows=[_row(0, 0.0, title="Same", video_id="vidA", dist=0.0)], all_rows=all_rows)
    retriever = R.Retriever.__new__(R.Retriever)
    retriever._store = store
    retriever.context_window = 2

    with patch.object(R, "embed_query", return_value=np.array([1.0], np.float32)), \
         patch.object(R, "embed_query_image", return_value=np.array([1.0], np.float32)):
        groups = retriever.query_with_context("x", top_k=1)

    # Every expanded frame must belong to vidA only.
    assert {r.video_id for group in groups for r in group} == {"vidA"}


def test_answer_calls_llm_with_excerpts():
    store = _FakeStore(
        text_rows=[_row(0, 0.0, desc="a diagram", tr="here we discuss")],
        all_rows=[_row(0, 0.0, desc="a diagram", tr="here we discuss")],
    )
    retriever = R.Retriever.__new__(R.Retriever)
    retriever._store = store
    retriever.context_window = 0

    llm = MagicMock()
    llm.complete.return_value = "The answer is 42."

    with patch.object(R, "embed_query", return_value=np.array([1.0], np.float32)), \
         patch.object(R, "embed_query_image", return_value=np.array([1.0], np.float32)):
        answer, groups = retriever.answer("what?", llm, top_k=1)

    assert answer == "The answer is 42."
    prompt = llm.complete.call_args[0][0]
    assert "what?" in prompt
    assert "a diagram" in prompt
    assert len(groups) == 1

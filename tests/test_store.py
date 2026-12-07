"""Tests for LanceDBStore row building and key handling (no real lancedb needed)."""

from __future__ import annotations

import base64

import numpy as np

from video_analyzer.models import AlignedFrame, KeyFrame, TranscriptSegment
from video_analyzer.store.lancedb_store import LanceDBStore, _sql_literal


class _FakeTable:
    def __init__(self):
        self.added: list[dict] = []
        self.deleted: list[str] = []

    def delete(self, where: str):
        self.deleted.append(where)

    def add(self, rows):
        self.added.extend(rows)


class _FakeDB:
    def __init__(self, has_table: bool):
        self._has = has_table
        self.table = _FakeTable()
        self.created = None

    def table_names(self):
        return ["frames"] if self._has else []

    def open_table(self, name):
        return self.table

    def create_table(self, name, data):
        self.created = data
        self.table.added.extend(data)
        return self.table


def _frame(idx: int, ts: float, jpeg: bytes, desc: str = "", text: str = "", emb=None):
    kf = KeyFrame(frame_idx=idx, timestamp=ts, image=jpeg, description=desc)
    af = AlignedFrame(frame=kf, segments=[TranscriptSegment(text, ts, ts + 1)] if text else [])
    af.text_embedding = emb
    return af


def test_upsert_base64s_jpeg_bytes_directly():
    """Regression: frame.image is already JPEG bytes; must not call Image.fromarray on it."""
    jpeg = b"\xff\xd8\xff\xe0raw-jpeg-bytes\xff\xd9"
    store = LanceDBStore(store_path=None)  # type: ignore[arg-type]
    db = _FakeDB(has_table=False)
    store._db = db

    store.upsert([_frame(0, 0.0, jpeg)], video_id="vid1", video_title="Title")

    rows = db.created
    assert rows[0]["image_b64"] == base64.standard_b64encode(jpeg).decode()
    assert rows[0]["video_id"] == "vid1"
    assert rows[0]["video_title"] == "Title"


def test_upsert_keys_delete_on_video_id_not_title():
    """Regression: delete must use video_id so a title apostrophe can't break SQL,
    and two videos sharing a title don't overwrite each other."""
    store = LanceDBStore(store_path=None)  # type: ignore[arg-type]
    db = _FakeDB(has_table=True)
    store._db = db

    store.upsert([_frame(0, 0.0, b"\xff\xd8x")], video_id="abc123", video_title="Don't Panic")

    assert db.table.deleted == ["video_id = 'abc123'"]
    assert db.table.added[0]["video_id"] == "abc123"


def test_sql_literal_escapes_apostrophes():
    assert _sql_literal("Don't") == "'Don''t'"
    assert _sql_literal("plain") == "'plain'"


def test_upsert_empty_frames_is_noop():
    store = LanceDBStore(store_path=None)  # type: ignore[arg-type]
    db = _FakeDB(has_table=False)
    store._db = db
    store.upsert([], video_id="x", video_title="y")
    assert db.created is None

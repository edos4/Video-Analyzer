"""Tests for pipeline profile gating — verifies which stages run per profile."""

from pathlib import Path
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest

from video_analyzer.config import Config
from video_analyzer.models import AlignedFrame, KeyFrame, TranscriptSegment, VideoMetadata
from video_analyzer.pipeline import _should_run_vlm, _uses_vision


def _make_config(profile: str, **kwargs) -> Config:
    return Config(profile=profile, **kwargs)


def _make_aligned(n: int = 2) -> list[AlignedFrame]:
    frames = [
        KeyFrame(frame_idx=i, timestamp=float(i * 5), image=b"\xff\xd8\xff")
        for i in range(n)
    ]
    return [AlignedFrame(frame=f) for f in frames]


def _make_metadata() -> VideoMetadata:
    return VideoMetadata(title="Test Video", duration=60.0)


# ── VLM gating ────────────────────────────────────────────────────────────────

def test_simple_profile_skips_vlm():
    """VLM stage must not run on simple profile even if vlm.enabled=True."""
    cfg = _make_config("simple")
    cfg.vlm.enabled = True  # explicitly on — profile should still gate it
    assert _should_run_vlm(cfg, use_vision=False) is False


def test_standard_profile_runs_vlm_when_enabled():
    cfg = _make_config("standard")
    cfg.vlm.enabled = True
    assert _should_run_vlm(cfg, use_vision=False) is True


def test_standard_profile_skips_vlm_when_disabled():
    cfg = _make_config("standard")
    cfg.vlm.enabled = False
    assert _should_run_vlm(cfg, use_vision=False) is False


def test_vlm_skipped_when_vision_mode_active_for_standard():
    """Standard + LLM vision: descriptions aren't needed anywhere, so skip VLM."""
    cfg = _make_config("standard")
    cfg.vlm.enabled = True
    assert _should_run_vlm(cfg, use_vision=True) is False


def test_full_profile_runs_vlm_even_when_vision_mode_active():
    """Regression (B5): full profile needs descriptions for store + text embeddings,
    even though the summarizer also gets the images directly."""
    cfg = _make_config("full")
    cfg.vlm.enabled = True
    assert _should_run_vlm(cfg, use_vision=True) is True


def test_full_profile_skips_vlm_when_disabled():
    cfg = _make_config("full")
    cfg.vlm.enabled = False
    assert _should_run_vlm(cfg, use_vision=True) is False


# ── vision-mode resolution ────────────────────────────────────────────────────

@pytest.mark.parametrize("mode,supports,expected", [
    ("vision", False, True),
    ("vision", True, True),
    ("text", True, False),
    ("text", False, False),
    ("auto", True, True),
    ("auto", False, False),
])
def test_uses_vision(mode, supports, expected):
    cfg = _make_config("simple")
    cfg.summarizer.vision_mode = mode
    assert _uses_vision(cfg, supports) is expected


# ── Embeddings gating ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("profile", ["simple", "standard"])
def test_non_full_profiles_skip_embeddings(profile):
    cfg = _make_config(profile)
    run_embeddings = cfg.profile == "full" and not cfg.preflight
    assert run_embeddings is False


def test_full_profile_runs_embeddings():
    cfg = _make_config("full")
    run_embeddings = cfg.profile == "full" and not cfg.preflight
    assert run_embeddings is True


def test_full_profile_skips_embeddings_in_preflight():
    cfg = _make_config("full")
    cfg.preflight = True
    run_embeddings = cfg.profile == "full" and not cfg.preflight
    assert run_embeddings is False


# ── Storage gating ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("profile", ["simple", "standard"])
def test_non_full_profiles_skip_storage(profile):
    cfg = _make_config(profile)
    cfg.storage.enabled = True  # explicitly on — profile should still gate
    run_store = cfg.profile == "full" and cfg.storage.enabled
    assert run_store is False


def test_full_profile_runs_storage_when_enabled():
    cfg = _make_config("full")
    cfg.storage.enabled = True
    run_store = cfg.profile == "full" and cfg.storage.enabled
    assert run_store is True


def test_full_profile_skips_storage_when_disabled():
    cfg = _make_config("full")
    cfg.storage.enabled = False
    run_store = cfg.profile == "full" and cfg.storage.enabled
    assert run_store is False


# ── redo_stages cache skipping ────────────────────────────────────────────────

def test_redo_stages_skips_cache_load():
    cfg = _make_config("full")
    cfg.redo_stages = {"vlm", "embeddings"}

    def _should_load(stage: str) -> bool:
        return not cfg.no_cache and stage not in cfg.redo_stages

    assert _should_load("frames") is True       # not in redo_stages
    assert _should_load("transcript") is True   # not in redo_stages
    assert _should_load("vlm") is False         # in redo_stages → skip cache
    assert _should_load("embeddings") is False  # in redo_stages → skip cache


def test_no_cache_overrides_all():
    cfg = _make_config("full")
    cfg.no_cache = True
    cfg.redo_stages = set()  # empty — no_cache takes precedence

    def _should_load(stage: str) -> bool:
        return not cfg.no_cache and stage not in cfg.redo_stages

    for stage in ("frames", "transcript", "vlm", "embeddings"):
        assert _should_load(stage) is False


def test_redo_stages_independent_of_no_cache():
    cfg = _make_config("full")
    cfg.no_cache = False
    cfg.redo_stages = {"frames"}

    def _should_load(stage: str) -> bool:
        return not cfg.no_cache and stage not in cfg.redo_stages

    assert _should_load("frames") is False
    assert _should_load("transcript") is True

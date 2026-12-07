"""Tests for config loading, profile defaults, and find_and_load."""

import tempfile
from pathlib import Path

import pytest
import yaml

from video_analyzer.config import (
    CACHEABLE_STAGES,
    DEFAULT_CONFIG_PATHS,
    Config,
    StorageConfig,
)


@pytest.fixture(autouse=True)
def _isolate_default_config_paths(monkeypatch):
    """Keep tests hermetic: don't pick up a real ./video-analyzer.yaml or
    ~/.config/... config that happens to exist on the machine."""
    import video_analyzer.config as config_module
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATHS", [])


# ── Defaults ──────────────────────────────────────────────────────────────────

def test_no_config_gives_simple_profile():
    cfg, path = Config.find_and_load()
    assert cfg.profile == "simple"
    assert path is None


def test_no_config_storage_disabled():
    cfg, _ = Config.find_and_load()
    assert cfg.storage.enabled is False


def test_no_config_transcript_order():
    cfg, _ = Config.find_and_load()
    assert cfg.transcript.providers == ["youtube_captions", "whisper"]


def test_no_config_redo_stages_empty():
    cfg, _ = Config.find_and_load()
    assert cfg.redo_stages == set()


def test_runtime_flags_not_in_yaml(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("profile: full\n")
    cfg = Config.from_yaml(cfg_file)
    dumped = yaml.safe_load(cfg.model_dump_json())
    # redo_stages is a runtime field — it should default to empty when loaded from YAML
    assert cfg.redo_stages == set()
    assert cfg.preflight is False
    assert cfg.no_cache is False


# ── find_and_load with explicit path ──────────────────────────────────────────

def test_find_and_load_explicit_path(tmp_path):
    cfg_file = tmp_path / "my.yaml"
    cfg_file.write_text("profile: standard\ngoal: test goal\n")
    cfg, path = Config.find_and_load(cfg_file)
    assert cfg.profile == "standard"
    assert cfg.goal == "test goal"
    assert path == cfg_file


def test_find_and_load_explicit_path_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        Config.find_and_load(tmp_path / "nonexistent.yaml")


# ── find_and_load default path search ─────────────────────────────────────────

def test_find_and_load_discovers_default_path(tmp_path, monkeypatch):
    # Patch DEFAULT_CONFIG_PATHS to point at a temp file
    cfg_file = tmp_path / "video-analyzer.yaml"
    cfg_file.write_text("profile: full\n")

    import video_analyzer.config as config_module
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATHS", [cfg_file])

    cfg, path = Config.find_and_load()
    assert cfg.profile == "full"
    assert path == cfg_file


def test_find_and_load_tries_paths_in_order(tmp_path, monkeypatch):
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    second.write_text("profile: standard\n")  # only second exists

    import video_analyzer.config as config_module
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATHS", [first, second])

    cfg, path = Config.find_and_load()
    assert cfg.profile == "standard"
    assert path == second


# ── Profile field ─────────────────────────────────────────────────────────────

def test_profile_field_defaults_to_full_from_yaml(tmp_path):
    # A YAML without profile field should load as "full" (backward compat default)
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("goal: test\n")
    cfg = Config.from_yaml(cfg_file)
    assert cfg.profile == "full"


@pytest.mark.parametrize("profile", ["simple", "standard", "full"])
def test_profile_roundtrip(tmp_path, profile):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(f"profile: {profile}\n")
    cfg = Config.from_yaml(cfg_file)
    assert cfg.profile == profile


def test_invalid_profile_rejected(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("profile: ultra\n")
    with pytest.raises(Exception):  # Pydantic ValidationError
        Config.from_yaml(cfg_file)


# ── CACHEABLE_STAGES ──────────────────────────────────────────────────────────

def test_cacheable_stages_complete():
    assert CACHEABLE_STAGES == {"frames", "transcript", "vlm", "embeddings"}


# ── apply_local_preset ────────────────────────────────────────────────────────

def test_apply_local_preset():
    cfg = Config()
    cfg.apply_local_preset()
    assert cfg.vlm.backend == "transformers"
    assert cfg.summarizer.backend == "openai_compat"
    assert cfg.summarizer.base_url is not None

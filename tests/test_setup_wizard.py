"""Tests for setup wizard config generation and dep checks."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from video_analyzer.setup_wizard import (
    _build_config_dict,
    _check_profile_deps,
    _can_import,
    _write_config,
)

# ── _build_config_dict ────────────────────────────────────────────────────────

def _base_answers(**overrides):
    return {
        "profile": "simple",
        "summarizer_backend": "anthropic",
        "summarizer_model": "claude-sonnet-4-6",
        "vlm_backend": "openai_compat",
        "vlm_model": "qwen2.5-vl:7b",
        **overrides,
    }


def test_simple_profile_disables_vlm_and_storage():
    cfg = _build_config_dict(_base_answers(profile="simple"))
    assert cfg["vlm"]["enabled"] is False
    assert cfg["storage"]["enabled"] is False
    assert "embeddings" not in cfg


def test_standard_profile_enables_vlm_disables_storage():
    cfg = _build_config_dict(_base_answers(
        profile="standard",
        vlm_base_url="http://localhost:11434/v1",
    ))
    assert cfg["vlm"]["enabled"] is True
    assert cfg["storage"]["enabled"] is False
    assert "embeddings" not in cfg


def test_full_profile_enables_everything():
    cfg = _build_config_dict(_base_answers(
        profile="full",
        vlm_base_url="http://localhost:11434/v1",
    ))
    assert cfg["vlm"]["enabled"] is True
    assert cfg["storage"]["enabled"] is True
    assert "embeddings" in cfg
    assert cfg["embeddings"]["image_encoder"] == "siglip2"
    assert cfg["embeddings"]["text_encoder"] == "bge-m3"


def test_transcript_order_in_generated_config():
    cfg = _build_config_dict(_base_answers())
    assert cfg["transcript"]["providers"] == ["youtube_captions", "whisper"]


def test_openai_compat_summarizer_includes_base_url():
    cfg = _build_config_dict(_base_answers(
        summarizer_backend="openai_compat",
        summarizer_base_url="http://localhost:11434/v1",
        summarizer_model="qwen2.5:7b",
    ))
    assert cfg["summarizer"]["base_url"] == "http://localhost:11434/v1"


def test_anthropic_summarizer_no_base_url():
    cfg = _build_config_dict(_base_answers(summarizer_backend="anthropic"))
    assert "base_url" not in cfg["summarizer"]


def test_vlm_base_url_included_for_openai_compat():
    cfg = _build_config_dict(_base_answers(
        profile="standard",
        vlm_backend="openai_compat",
        vlm_base_url="http://localhost:11434/v1",
    ))
    assert cfg["vlm"]["base_url"] == "http://localhost:11434/v1"


# ── _write_config ─────────────────────────────────────────────────────────────

def test_write_config_creates_file(tmp_path):
    path = tmp_path / "config.yaml"
    cfg = _build_config_dict(_base_answers())
    _write_config(path, cfg, "simple")
    assert path.exists()


def test_write_config_has_header_comment(tmp_path):
    path = tmp_path / "config.yaml"
    _write_config(path, _build_config_dict(_base_answers()), "simple")
    content = path.read_text()
    assert "# video-analyzer configuration" in content
    assert "Profile: simple" in content


def test_write_config_is_valid_yaml(tmp_path):
    path = tmp_path / "config.yaml"
    _write_config(path, _build_config_dict(_base_answers()), "simple")
    # Strip comment lines and parse remainder
    body = "\n".join(
        line for line in path.read_text().splitlines()
        if not line.startswith("#")
    )
    data = yaml.safe_load(body)
    assert data["profile"] == "simple"


def test_write_config_creates_parent_dirs(tmp_path):
    path = tmp_path / "subdir" / "nested" / "config.yaml"
    _write_config(path, _build_config_dict(_base_answers()), "simple")
    assert path.exists()


# ── _check_profile_deps ───────────────────────────────────────────────────────

def test_simple_profile_always_passes():
    # simple has no extra deps — should always return True
    assert _check_profile_deps("simple") is True


def test_standard_passes_when_torch_present():
    with patch("video_analyzer.setup_wizard._can_import", return_value=True):
        assert _check_profile_deps("standard") is True


def test_standard_fails_when_torch_missing(capsys):
    with patch("video_analyzer.setup_wizard._can_import", return_value=False):
        result = _check_profile_deps("standard")
    assert result is False
    # Should have printed a hint
    captured = capsys.readouterr()
    assert "standard" in captured.out
    assert "pip install" in captured.out


def test_full_fails_when_deps_missing(capsys):
    with patch("video_analyzer.setup_wizard._can_import", return_value=False):
        result = _check_profile_deps("full")
    assert result is False
    captured = capsys.readouterr()
    assert "video-analyzer[full]" in captured.out


# ── _can_import ───────────────────────────────────────────────────────────────

def test_can_import_real_module():
    assert _can_import("pathlib") is True
    assert _can_import("json") is True


def test_can_import_missing_module():
    assert _can_import("_nonexistent_module_xyz_") is False

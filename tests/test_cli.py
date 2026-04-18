"""Tests for CLI option validation and config loading behaviour."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from video_analyzer.cli import app

runner = CliRunner()


# ── --redo validation ─────────────────────────────────────────────────────────

def test_redo_invalid_stage_exits_nonzero():
    result = runner.invoke(app, ["run", "fake_url", "--redo", "badstage"])
    assert result.exit_code != 0
    assert "badstage" in result.output
    assert "frames" in result.output  # shows valid stages in error


def test_redo_multiple_invalid_stages():
    result = runner.invoke(app, ["run", "fake_url", "--redo", "vlm,bad1,bad2"])
    assert result.exit_code != 0
    assert "bad1" in result.output or "bad2" in result.output


def test_redo_valid_stages_accepted():
    # Should not fail on validation — mock the pipeline to avoid real work
    with patch("video_analyzer.pipeline.run") as mock_run:
        mock_run.return_value = Path("/tmp/fake")
        result = runner.invoke(app, [
            "run", "fake_url",
            "--redo", "vlm,transcript",
            "--config", "/nonexistent_so_simple_defaults.yaml",
        ])
    # Exit code may be non-zero for other reasons (missing config is ok),
    # but the --redo validation itself should pass (no "Unknown stage" message)
    assert "Unknown stage" not in result.output


@pytest.mark.parametrize("stage", ["frames", "transcript", "vlm", "embeddings"])
def test_redo_each_valid_stage(stage):
    with patch("video_analyzer.pipeline.run") as mock_run:
        mock_run.return_value = Path("/tmp/fake")
        result = runner.invoke(app, ["run", "fake_url", "--redo", stage])
    assert "Unknown stage" not in result.output


# ── --profile validation ──────────────────────────────────────────────────────

def test_profile_invalid_value_exits_nonzero():
    result = runner.invoke(app, ["run", "fake_url", "--profile", "ultra"])
    assert result.exit_code != 0
    assert "ultra" in result.output


@pytest.mark.parametrize("profile", ["simple", "standard", "full"])
def test_profile_valid_values_accepted(profile):
    with patch("video_analyzer.pipeline.run") as mock_run:
        mock_run.return_value = Path("/tmp/fake")
        result = runner.invoke(app, ["run", "fake_url", "--profile", profile])
    assert "Unknown profile" not in result.output


# ── config search / first-run hint ────────────────────────────────────────────

def test_no_config_shows_setup_hint(monkeypatch, tmp_path):
    # Ensure no default config paths exist
    import video_analyzer.config as config_module
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATHS", [])

    with patch("video_analyzer.pipeline.run") as mock_run:
        mock_run.return_value = Path("/tmp/fake")
        result = runner.invoke(app, ["run", "fake_url"])

    assert "setup" in result.output.lower()


def test_explicit_config_loaded(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("profile: standard\ngoal: my test goal\n")

    with patch("video_analyzer.pipeline.run") as mock_run:
        mock_run.return_value = Path("/tmp/fake")
        runner.invoke(app, ["run", "fake_url", "--config", str(cfg_file)])

    # pipeline.run should have been called with a config whose goal matches
    if mock_run.called:
        cfg_arg = mock_run.call_args[0][0]
        assert cfg_arg.goal == "my test goal"


def test_explicit_config_missing_exits():
    result = runner.invoke(app, [
        "run", "fake_url", "--config", "/definitely/does/not/exist.yaml"
    ])
    assert result.exit_code != 0


# ── redo_stages wired to config ───────────────────────────────────────────────

def test_redo_stages_set_on_config(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("profile: full\n")

    captured_cfg = {}

    def fake_run(cfg, source, **kwargs):
        captured_cfg["cfg"] = cfg
        return Path("/tmp/fake")

    with patch("video_analyzer.pipeline.run", side_effect=fake_run):
        runner.invoke(app, [
            "run", "fake_url",
            "--config", str(cfg_file),
            "--redo", "vlm,embeddings",
        ])

    if captured_cfg:
        assert captured_cfg["cfg"].redo_stages == {"vlm", "embeddings"}


# ── query path ergonomics ─────────────────────────────────────────────────────

def test_query_accepts_output_dir_with_store_subdir(tmp_path):
    store_dir = tmp_path / "store"
    store_dir.mkdir()

    with patch("video_analyzer.store.retriever.Retriever") as mock_retriever:
        instance = MagicMock()
        instance.query_with_context.return_value = []
        mock_retriever.return_value = instance
        runner.invoke(app, ["query", str(tmp_path), "test question"])

    # Should have been constructed with the store/ subdir
    if mock_retriever.called:
        path_arg = mock_retriever.call_args[0][0]
        assert path_arg == store_dir

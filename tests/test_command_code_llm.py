"""Tests for the CommandCodeLLM backend (headless `commandcode` CLI)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from video_analyzer.summarizer.command_code_llm import CommandCodeLLM


def _fake_proc(stdout="summary text", stderr="", returncode=0):
    proc = MagicMock()
    proc.stdout = stdout
    proc.stderr = stderr
    proc.returncode = returncode
    return proc


# ── binary resolution ─────────────────────────────────────────────────────────

def test_resolve_binary_uses_env_override(monkeypatch):
    monkeypatch.setenv("COMMAND_CODE_BIN", "/custom/path/commandcode")
    assert CommandCodeLLM._resolve_binary() == "/custom/path/commandcode"


def test_resolve_binary_finds_known_name(monkeypatch):
    monkeypatch.delenv("COMMAND_CODE_BIN", raising=False)

    def fake_which(name):
        return "/usr/bin/cmd" if name == "cmd" else None

    monkeypatch.setattr("shutil.which", fake_which)
    assert CommandCodeLLM._resolve_binary() == "/usr/bin/cmd"


def test_resolve_binary_raises_when_missing(monkeypatch):
    monkeypatch.delenv("COMMAND_CODE_BIN", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="commandcode CLI not found"):
        CommandCodeLLM._resolve_binary()


# ── command construction ─────────────────────────────────────────────────────

def test_base_cmd_uses_yolo_headless_flags():
    llm = CommandCodeLLM(command="/usr/bin/commandcode")
    cmd = llm._base_cmd()
    assert cmd[0] == "/usr/bin/commandcode"
    assert "-p" in cmd
    assert "--yolo" in cmd
    assert "--no-session" in cmd
    assert "--skip-onboarding" in cmd
    assert "-m" not in cmd  # no model → commandcode default


def test_base_cmd_includes_model_when_set():
    llm = CommandCodeLLM(model="deepseek/deepseek-v4.1-flash", command="/usr/bin/commandcode")
    cmd = llm._base_cmd()
    assert "-m" in cmd
    assert cmd[cmd.index("-m") + 1] == "deepseek/deepseek-v4.1-flash"


# ── text completion ──────────────────────────────────────────────────────────

def test_complete_pipes_prompt_on_stdin():
    llm = CommandCodeLLM(command="/usr/bin/commandcode")
    with patch("subprocess.run", return_value=_fake_proc("the answer")) as run:
        out = llm.complete("Summarize this.")
    assert out == "the answer"
    kwargs = run.call_args.kwargs
    assert kwargs["input"] == "Summarize this."
    assert kwargs["text"] is True
    # Runs in a throwaway cwd, not the target project.
    assert kwargs["cwd"] is not None


def test_complete_raises_on_nonzero_exit():
    llm = CommandCodeLLM(command="/usr/bin/commandcode")
    with patch("subprocess.run", return_value=_fake_proc("", "boom", returncode=1)):
        with pytest.raises(RuntimeError, match="exited with code 1"):
            llm.complete("hi")


# ── vision completion ────────────────────────────────────────────────────────

def test_supports_vision():
    assert CommandCodeLLM.supports_vision is True


def test_complete_with_images_writes_frames_and_references_them():
    llm = CommandCodeLLM(command="/usr/bin/commandcode")
    images = [np.zeros((8, 8, 3), dtype=np.uint8), np.full((8, 8, 3), 255, dtype=np.uint8)]

    captured: dict = {}

    def fake_run(cmd, **kwargs):
        # Frames must exist in the working directory when the CLI runs.
        cwd = Path(kwargs["cwd"])
        captured["cwd"] = cwd
        captured["files"] = sorted(p.name for p in cwd.glob("*.jpg"))
        captured["prompt"] = kwargs["input"]
        return _fake_proc("a description")

    with patch("subprocess.run", side_effect=fake_run):
        out = llm.complete_with_images("Describe the frames.", images)

    assert out == "a description"
    assert captured["files"] == ["frame_0000.jpg", "frame_0001.jpg"]
    # Prompt tells the agent to read the frames, and lists them by name.
    assert "read_file" in captured["prompt"]
    assert "frame_0000.jpg" in captured["prompt"]
    assert "Describe the frames." in captured["prompt"]


def test_complete_with_images_includes_labels():
    """Regression (Q2): each frame line carries its timestamp label so the model
    can associate each image with the right transcript line."""
    llm = CommandCodeLLM(command="/usr/bin/commandcode")
    images = [np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((8, 8, 3), dtype=np.uint8)]

    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["prompt"] = kwargs["input"]
        return _fake_proc("desc")

    with patch("subprocess.run", side_effect=fake_run):
        llm.complete_with_images(
            "Describe.", images,
            labels=["Frame at 12.0s", "Frame at 24.0s"],
        )

    assert "Frame at 12.0s: frame_0000.jpg" in captured["prompt"]
    assert "Frame at 24.0s: frame_0001.jpg" in captured["prompt"]


def test_build_llm_registers_command_code_backend():
    from video_analyzer.config import Config
    from video_analyzer.summarizer.base import build_llm

    cfg = Config()
    cfg.summarizer.backend = "command_code"
    cfg.summarizer.model = "claude-sonnet-4-6"  # shared default → None

    with patch("shutil.which", return_value="/usr/bin/commandcode"):
        llm = build_llm(cfg)

    assert isinstance(llm, CommandCodeLLM)
    assert llm.model is None  # default model name not forwarded to commandcode

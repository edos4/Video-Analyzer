"""Tests for Whisper provider fallback chain and VAD (E2)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from video_analyzer.models import TranscriptSegment
from video_analyzer.transcript.whisper import WhisperProvider


def test_faster_whisper_enables_vad():
    """Regression (E2): vad_filter must be on so silence doesn't hallucinate."""
    provider = WhisperProvider(model_size="base")

    captured = {}

    class _Seg:
        def __init__(self, text, start, end):
            self.text, self.start, self.end = text, start, end

    model = MagicMock()
    model.transcribe.return_value = ([_Seg("hello", 0.0, 1.0)], MagicMock(duration=1.0))

    def fake_model_factory(*a, **k):
        return model

    with patch("faster_whisper.WhisperModel", side_effect=fake_model_factory):
        with patch.object(provider, "_transcribe_faster_whisper", wraps=provider._transcribe_faster_whisper) as _:
            segs = provider._transcribe_faster_whisper(Path("x.mp4"), "cpu")

    assert model.transcribe.call_args.kwargs["vad_filter"] is True
    assert [s.text for s in segs] == ["hello"]


def test_cuda_falls_back_to_transformers_then_cpu():
    """CUDA faster-whisper failure tries transformers CUDA, then CPU."""
    provider = WhisperProvider(model_size="base")

    calls = []

    def fw(path, device):
        calls.append(f"fw:{device}")
        if device == "cuda":
            raise RuntimeError("sm_100 unsupported")
        return [TranscriptSegment("cpu text", 0.0, 1.0)]

    def tf(path, device):
        calls.append(f"tf:{device}")
        raise RuntimeError("transformers cuda boom")

    with patch("video_analyzer.utils.get_device", return_value="cuda"), \
         patch.object(provider, "_transcribe_faster_whisper", side_effect=fw), \
         patch.object(provider, "_transcribe_transformers", side_effect=tf):
        segs = provider.transcribe(Path("x.mp4"))

    assert calls == ["fw:cuda", "tf:cuda", "fw:cpu"]
    assert [s.text for s in segs] == ["cpu text"]


def test_cuda_transformers_succeeds_before_cpu():
    provider = WhisperProvider(model_size="base")
    calls = []

    def fw(path, device):
        calls.append(f"fw:{device}")
        raise RuntimeError("nope")

    def tf(path, device):
        calls.append(f"tf:{device}")
        return [TranscriptSegment("gpu text", 0.0, 1.0)]

    with patch("video_analyzer.utils.get_device", return_value="cuda"), \
         patch.object(provider, "_transcribe_faster_whisper", side_effect=fw), \
         patch.object(provider, "_transcribe_transformers", side_effect=tf):
        segs = provider.transcribe(Path("x.mp4"))

    assert calls == ["fw:cuda", "tf:cuda"]
    assert [s.text for s in segs] == ["gpu text"]


def test_cpu_goes_straight_to_faster_whisper():
    provider = WhisperProvider(model_size="base")
    calls = []

    def fw(path, device):
        calls.append(f"fw:{device}")
        return [TranscriptSegment("x", 0.0, 1.0)]

    with patch("video_analyzer.utils.get_device", return_value="cpu"), \
         patch.object(provider, "_transcribe_faster_whisper", side_effect=fw):
        provider.transcribe(Path("x.mp4"))

    assert calls == ["fw:cpu"]

"""Whisper transcript providers.

Two backends:
- faster-whisper (ctranslate2): fastest, but doesn't support all GPU architectures (e.g. Blackwell sm_100)
- transformers (PyTorch native): works on any GPU torch supports, used as automatic CUDA fallback
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from video_analyzer.models import TranscriptSegment
from video_analyzer.transcript.base import TranscriptProvider


class WhisperProvider(TranscriptProvider):
    """Transcribes via faster-whisper, with an automatic fallback chain:
    faster-whisper CUDA → transformers CUDA → faster-whisper CPU.

    VAD is enabled so stretches of silence don't produce hallucinated text.
    """

    def __init__(self, model_size: str = "base"):
        self.model_size = model_size

    def transcribe(
        self,
        video_path: Path,
        url: str | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[TranscriptSegment]:
        from video_analyzer.utils import get_device
        device = get_device()

        if device == "cuda":
            try:
                return self._transcribe_faster_whisper(video_path, "cuda")
            except Exception as e:
                print(f"  faster-whisper CUDA failed ({type(e).__name__}: {e})")
            try:
                print("  Falling back to transformers CUDA…")
                return self._transcribe_transformers(video_path, "cuda")
            except Exception as e:
                print(f"  transformers CUDA failed ({type(e).__name__}: {e})")
            print("  Falling back to faster-whisper CPU…")

        return self._transcribe_faster_whisper(video_path, "cpu")

    # ------------------------------------------------------------------ #
    # faster-whisper (ctranslate2)
    # ------------------------------------------------------------------ #

    def _transcribe_faster_whisper(self, video_path: Path, device: str) -> list[TranscriptSegment]:
        from faster_whisper import WhisperModel
        from tqdm import tqdm

        compute_type = "float16" if device == "cuda" else "int8"
        model = WhisperModel(self.model_size, device=device, compute_type=compute_type)
        # vad_filter=True strips silence so the model doesn't invent words on it.
        segments_iter, info = model.transcribe(
            str(video_path), beam_size=5, vad_filter=True,
        )

        duration = info.duration or 0
        segs: list[TranscriptSegment] = []
        with tqdm(total=int(duration), desc=f"Transcribing (faster-whisper/{device})", unit="s") as bar:
            prev_end = 0.0
            for seg in segments_iter:
                segs.append(TranscriptSegment(text=seg.text.strip(), start=seg.start, end=seg.end))
                bar.update(int(seg.end) - int(prev_end))
                prev_end = seg.end

        return [s for s in segs if s.text]

    # ------------------------------------------------------------------ #
    # transformers (PyTorch native — supports any GPU torch does)
    # ------------------------------------------------------------------ #

    def _transcribe_transformers(self, video_path: Path, device: str) -> list[TranscriptSegment]:
        import torch
        from transformers import pipeline as hf_pipeline

        model_id = f"openai/whisper-{self.model_size}"
        dtype = torch.float16 if device == "cuda" else torch.float32

        pipe = hf_pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=device,
            torch_dtype=dtype,
            return_timestamps=True,
        )

        # The pipeline feeds video files to whisper via ffmpeg; chunk for memory.
        result = pipe(
            str(video_path),
            chunk_length_s=30,
            batch_size=8 if device == "cuda" else 1,
        )

        chunks = result.get("chunks", [])
        segs: list[TranscriptSegment] = []
        for chunk in chunks:
            text = chunk.get("text", "").strip()
            ts = chunk.get("timestamp", (0.0, 0.0)) or (0.0, 0.0)
            start = float(ts[0] or 0.0)
            end = float(ts[1] or start + 2.0)
            if text:
                segs.append(TranscriptSegment(text=text, start=start, end=end))

        return segs

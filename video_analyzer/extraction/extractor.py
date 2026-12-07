"""Frame extraction strategies: FixedInterval, PixelDiff (default), PySceneDetect."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import cv2
import numpy as np

from video_analyzer.ingestion.loader import VideoCapture
from video_analyzer.models import KeyFrame
from video_analyzer.utils import resize_image

# Thumbnail size used for pixel-diff comparison — small enough for speed, large enough to be meaningful
_DIFF_SIZE = (128, 72)


def _encode_bgr(bgr: np.ndarray, target_long_edge: int | None) -> bytes:
    """BGR frame → resized RGB JPEG bytes (resize before encode, not after)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if target_long_edge:
        rgb = resize_image(rgb, target_long_edge)
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class FrameExtractor(ABC):
    @abstractmethod
    def extract(
        self,
        cap: VideoCapture,
        progress_cb: Callable[[int, int], None] | None = None,
        target_long_edge: int | None = None,
    ) -> list[KeyFrame]:
        """Extract key frames.

        When `target_long_edge` is set, frames are resized to it before JPEG
        encoding so full-resolution frames are never encoded then thrown away.
        """


class FixedIntervalExtractor(FrameExtractor):
    """Sample one frame every N frames."""

    def __init__(self, every_n_frames: int = 30):
        self.every_n_frames = every_n_frames

    def extract(
        self,
        cap: VideoCapture,
        progress_cb=None,
        target_long_edge: int | None = None,
    ) -> list[KeyFrame]:
        from tqdm import tqdm

        frames: list[KeyFrame] = []
        cap._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0
        with tqdm(total=cap.frame_count, desc="Extracting frames", unit="fr") as bar:
            while True:
                # grab() advances without decoding; only retrieve() the frames we keep.
                if not cap._cap.grab():
                    break
                if frame_idx % self.every_n_frames == 0:
                    ret, bgr = cap._cap.retrieve()
                    if ret:
                        frames.append(KeyFrame(
                            frame_idx=frame_idx,
                            timestamp=frame_idx / cap.fps,
                            image=_encode_bgr(bgr, target_long_edge),
                        ))
                frame_idx += 1
                bar.update(1)
        return frames


class PixelDiffExtractor(FrameExtractor):
    """Keyframe extraction by normalized pixel difference — mirrors ffmpeg's select=gt(scene,N).

    Selects a frame when the mean absolute pixel difference from the last selected frame
    exceeds `threshold` (normalized 0–1). Also guarantees a minimum frame density of
    one frame per `min_interval_secs` so sparse videos (long static slides, black screens)
    are still covered.

    Works well for screen recordings, presentations, and film alike.
    """

    def __init__(self, threshold: float = 0.05, min_interval_secs: float = 5.0):
        self.threshold = threshold
        self.min_interval_secs = min_interval_secs

    def extract(
        self,
        cap: VideoCapture,
        progress_cb=None,
        target_long_edge: int | None = None,
    ) -> list[KeyFrame]:
        from tqdm import tqdm

        frames: list[KeyFrame] = []
        min_interval_frames = max(1, int(self.min_interval_secs * cap.fps))
        last_selected_idx = -min_interval_frames  # force first frame to be selected
        last_thumb: np.ndarray | None = None

        cap._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0

        with tqdm(total=cap.frame_count, desc="Extracting keyframes", unit="fr") as bar:
            while True:
                ret, bgr = cap._cap.read()
                if not ret:
                    break

                # Compute diff at thumbnail resolution (fast)
                thumb = cv2.resize(bgr, _DIFF_SIZE)
                frames_since_last = frame_idx - last_selected_idx

                if last_thumb is None:
                    diff = 1.0  # force-select first frame
                else:
                    diff = np.mean(np.abs(thumb.astype(np.float32) - last_thumb.astype(np.float32))) / 255.0

                if diff >= self.threshold or frames_since_last >= min_interval_frames:
                    frames.append(KeyFrame(
                        frame_idx=frame_idx,
                        timestamp=frame_idx / cap.fps,
                        image=_encode_bgr(bgr, target_long_edge),
                    ))
                    last_selected_idx = frame_idx
                    last_thumb = thumb

                frame_idx += 1
                bar.update(1)

        return frames


class PySceneDetectExtractor(FrameExtractor):
    """PySceneDetect ContentDetector with a minimum-density floor."""

    def __init__(self, threshold: float = 15.0, min_interval_secs: float = 30.0):
        self.threshold = threshold
        self.min_interval_secs = min_interval_secs

    def extract(
        self,
        cap: VideoCapture,
        progress_cb=None,
        target_long_edge: int | None = None,
    ) -> list[KeyFrame]:
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector

        video = open_video(str(cap.path))
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=self.threshold))
        scene_manager.detect_scenes(video, show_progress=True)
        scene_list = scene_manager.get_scene_list()

        # Collect scene boundary timestamps, then read all needed frames in a single pass
        scene_ts_set: set[float] = set()
        scene_idx_map: dict[int, float] = {}  # frame_idx → timestamp
        for start_tc, _end_tc in scene_list:
            fi = start_tc.get_frames()
            ts = start_tc.get_seconds()
            scene_idx_map[fi] = ts
            scene_ts_set.add(ts)

        # Add density floor frame indices
        interval_frames = max(1, int(self.min_interval_secs * cap.fps))
        fi = 0
        while fi < cap.frame_count:
            ts = fi / cap.fps
            half = self.min_interval_secs / 2
            if not any(abs(ts - t) < half for t in scene_ts_set):
                scene_idx_map[fi] = ts
                scene_ts_set.add(ts)
            fi += interval_frames

        # Single pass: grab every frame, retrieve only the selected indices.
        selected = sorted(scene_idx_map.keys())
        wanted = set(selected)
        scene_frames: list[KeyFrame] = []
        cap._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0
        max_idx = selected[-1] if selected else -1
        while frame_idx <= max_idx:
            if not cap._cap.grab():
                break
            if frame_idx in wanted:
                ret, bgr = cap._cap.retrieve()
                if ret:
                    scene_frames.append(KeyFrame(
                        frame_idx=frame_idx,
                        timestamp=scene_idx_map[frame_idx],
                        image=_encode_bgr(bgr, target_long_edge),
                    ))
            frame_idx += 1

        return scene_frames


def build_extractor(config: "Config") -> FrameExtractor:  # noqa: F821
    cfg = config.frames
    if cfg.extractor == "fixed_interval":
        return FixedIntervalExtractor(every_n_frames=cfg.every_n_frames)
    if cfg.extractor == "pixel_diff":
        return PixelDiffExtractor(threshold=cfg.pixel_diff_threshold, min_interval_secs=cfg.min_interval_secs)
    if cfg.extractor == "pyscenedetect":
        return PySceneDetectExtractor(threshold=cfg.pyscenedetect_threshold, min_interval_secs=cfg.min_interval_secs)
    raise ValueError(f"Unknown extractor: {cfg.extractor}")

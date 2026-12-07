"""Device detection, resolution helpers, file caching, URL normalization."""

from __future__ import annotations

# Ensure ffmpeg binary is available — static-ffmpeg adds it to PATH if not already present.
try:
    import static_ffmpeg
    static_ffmpeg.add_paths()
except ImportError:
    pass  # system ffmpeg expected to be on PATH

# Pre-load CUDA libraries so ctranslate2 (faster-whisper) can find them via dlopen.
#
# Problem: ctranslate2 calls dlopen("libcublas.so.12") which searches LD_LIBRARY_PATH
# and system paths — but pip-installed nvidia packages land in site-packages/nvidia/*/lib/
# and PyTorch bundles its copy in site-packages/torch/lib/, neither of which is on those paths.
#
# Fix: explicitly load the libraries via ctypes before ctranslate2 imports. Once a library
# is loaded into the process, subsequent dlopen calls for the same soname hit the cache.
def _preload_cuda_libs() -> None:
    import ctypes
    import glob
    import os
    import site

    # Libraries ctranslate2 needs, in dependency order
    _CUDA_LIBS = [
        "libcudart.so.12",
        "libcublas.so.12",
        "libcublasLt.so.12",
        "libcudnn.so.9",
        "libcudnn.so.8",   # older cudnn fallback
    ]

    # Candidate search paths: pip nvidia packages + torch bundled libs
    search_dirs: list[str] = []
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        search_dirs.extend(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
        search_dirs.append(os.path.join(sp, "torch", "lib"))

    for lib_name in _CUDA_LIBS:
        try:
            ctypes.CDLL(lib_name)  # already on system path — nothing to do
        except OSError:
            for d in search_dirs:
                candidate = os.path.join(d, lib_name)
                if os.path.exists(candidate):
                    try:
                        ctypes.CDLL(candidate)
                    except OSError:
                        pass
                    break


try:
    import torch as _torch
    if _torch.cuda.is_available():
        _preload_cuda_libs()
except Exception:
    pass  # best-effort; Whisper will fall back to CPU if libs still missing

import hashlib
import json
import os
import pickle
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

if TYPE_CHECKING:
    import numpy as np


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

def get_device() -> str:
    try:
        import torch
    except ImportError:
        # torch is optional (simple profile). Callers that truly need it — the
        # transformers VLM and embedding encoders — import it themselves; the
        # ctranslate2-based whisper path just wants a CPU/CUDA hint.
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def get_processing_resolution(duration_seconds: float, video_long_edge: int) -> int:
    """Auto-select processing resolution: 1080p for videos < 1h, 720p for >=1h.
    Never upscales beyond actual source resolution."""
    default = 1920 if duration_seconds < 3600 else 1280
    return min(default, video_long_edge)


def encode_jpeg(image: "np.ndarray", quality: int = 92) -> bytes:
    """Encode an HWC RGB uint8 ndarray to JPEG bytes."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def resize_image(image: "np.ndarray", long_edge: int) -> "np.ndarray":
    """Resize image so its longer dimension equals long_edge (preserves aspect ratio)."""
    import cv2
    import numpy as np
    h, w = image.shape[:2]
    if max(h, w) <= long_edge:
        return image
    scale = long_edge / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def normalize_embeddings(embeddings: "np.ndarray") -> "np.ndarray":
    """L2-normalize rows; zero-vectors are left as-is (norm treated as 1)."""
    import numpy as np
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return embeddings / norms


def resize_jpeg(image_bytes: bytes, long_edge: int) -> bytes:
    """Decode JPEG bytes, resize to long_edge, re-encode as JPEG."""
    import io
    import numpy as np
    from PIL import Image
    arr = np.array(Image.open(io.BytesIO(image_bytes)))
    return encode_jpeg(resize_image(arr, long_edge))


# ---------------------------------------------------------------------------
# File / title helpers
# ---------------------------------------------------------------------------

def sanitize_title(title: str, max_len: int = 80) -> str:
    """Strip special chars, replace spaces/slashes with _, truncate to max_len."""
    sanitized = re.sub(r"[^\w\s-]", "", title)
    sanitized = re.sub(r"[\s/\\]+", "_", sanitized).strip("_")
    return sanitized[:max_len] or "video"


# ---------------------------------------------------------------------------
# YouTube URL normalization
# ---------------------------------------------------------------------------

YOUTUBE_KEEP_PARAMS = {"v", "t"}  # keep video id and optional start time

# Path prefixes that carry the video id as the next segment, e.g.
# youtube.com/shorts/<id>, /embed/<id>, /live/<id>, /v/<id>.
_YOUTUBE_ID_PATH_PREFIXES = ("shorts", "embed", "live", "v")


def youtube_video_id(url: str) -> str | None:
    """Return the 11-char YouTube video id from any common URL shape, else None.

    Handles watch?v=, youtu.be/<id>, /shorts/<id>, /embed/<id>, /live/<id>, /v/<id>.
    """
    parsed = urlparse(url)
    netloc = parsed.netloc.lower()

    if netloc in ("youtu.be", "www.youtu.be"):
        vid = parsed.path.lstrip("/").split("/")[0]
        return vid or None

    if "youtube.com" not in netloc:
        return None

    qs = parse_qs(parsed.query)
    if qs.get("v"):
        return qs["v"][0]

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) >= 2 and parts[0] in _YOUTUBE_ID_PATH_PREFIXES:
        return parts[1]
    return None


def normalize_youtube_url(url: str) -> str:
    """Strip playlist, index, and other irrelevant params from a YouTube URL.

    Handles youtu.be short links and /shorts/, /embed/, /live/ paths by
    rewriting them to the canonical watch?v=ID form.
    """
    parsed = urlparse(url)

    # Convert youtu.be/ID → youtube.com/watch?v=ID
    if parsed.netloc in ("youtu.be", "www.youtu.be"):
        video_id = parsed.path.lstrip("/")
        qs = parse_qs(parsed.query)
        params: dict[str, str] = {"v": video_id}
        if "t" in qs:
            params["t"] = qs["t"][0]
        return "https://www.youtube.com/watch?" + urlencode(params)

    if "youtube.com" not in parsed.netloc:
        return url  # not a YouTube URL — return as-is

    # /shorts/<id>, /embed/<id>, /live/<id>, /v/<id> → watch?v=<id>
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) >= 2 and parts[0] in _YOUTUBE_ID_PATH_PREFIXES:
        qs = parse_qs(parsed.query)
        params = {"v": parts[1]}
        if "t" in qs:
            params["t"] = qs["t"][0]
        return "https://www.youtube.com/watch?" + urlencode(params)

    qs = parse_qs(parsed.query)
    filtered = {k: v[0] for k, v in qs.items() if k in YOUTUBE_KEEP_PARAMS}
    new_query = urlencode(filtered)
    return urlunparse(parsed._replace(query=new_query))


def is_youtube_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.netloc in (
        "youtube.com", "www.youtube.com", "youtu.be", "www.youtu.be",
        "m.youtube.com",
    )


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

def _cache_key(file_path: Path, config_section: Any) -> str:
    stat = file_path.stat()
    config_hash = hashlib.sha256(
        json.dumps(config_section, sort_keys=True, default=str).encode()
    ).hexdigest()[:8]
    return f"{stat.st_size}_{stat.st_mtime_ns}_{config_hash}"


def cache_load(cache_dir: Path, stage: str, file_path: Path, config_section: Any) -> Any | None:
    """Return cached value for stage, or None if missing/stale."""
    key = _cache_key(file_path, config_section)
    cache_file = cache_dir / f"{stage}_{key}.pkl"
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            return pickle.load(f)
    return None


def cache_save(cache_dir: Path, stage: str, file_path: Path, config_section: Any, value: Any) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _cache_key(file_path, config_section)
    cache_file = cache_dir / f"{stage}_{key}.pkl"
    with open(cache_file, "wb") as f:
        pickle.dump(value, f)

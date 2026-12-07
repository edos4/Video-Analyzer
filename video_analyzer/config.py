"""Pydantic config tree — loadable from YAML/TOML or constructed in Python."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

Profile = Literal["simple", "standard", "full"]

# Stages that can be invalidated individually via --redo
CACHEABLE_STAGES = {"frames", "transcript", "vlm", "embeddings"}

# Default config search paths (in order of precedence after explicit --config)
DEFAULT_CONFIG_PATHS = [
    Path("./video-analyzer.yaml"),
    Path("./config.yaml"),
    Path.home() / ".config" / "video-analyzer" / "config.yaml",
]


class DeduplicationConfig(BaseModel):
    phash: bool = True
    phash_threshold: int = 5
    embedding_similarity: bool = False
    embedding_min_frames: int = 50
    similarity_threshold: float = 0.95


class FramesConfig(BaseModel):
    extractor: Literal["fixed_interval", "pyscenedetect", "pixel_diff"] = "pixel_diff"
    pyscenedetect_threshold: float = 15.0
    pixel_diff_threshold: float = 0.05
    min_interval_secs: float = 5.0
    every_n_frames: int = 30
    processing_resolution: int | None = None
    dedup: DeduplicationConfig = Field(default_factory=DeduplicationConfig)


class TranscriptConfig(BaseModel):
    providers: list[Literal["youtube_captions", "whisper"]] = ["youtube_captions", "whisper"]
    whisper_model: str = "base"


class VLMConfig(BaseModel):
    enabled: bool = True
    backend: Literal["openai_compat", "anthropic", "transformers"] = "openai_compat"
    model: str = "qwen2.5-vl:7b"
    base_url: str = "http://localhost:11434/v1"
    concurrency: int = 4


class EmbeddingsConfig(BaseModel):
    image_encoder: Literal["siglip2", "clip"] = "siglip2"
    text_encoder: Literal["bge-m3", "sentence-transformers"] = "bge-m3"


class RetrievalConfig(BaseModel):
    context_window: int = 2


class StorageConfig(BaseModel):
    enabled: bool = False
    backend: Literal["lancedb"] = "lancedb"


class SummarizerConfig(BaseModel):
    backend: Literal["anthropic", "openai_compat", "claude_code", "command_code"] = "anthropic"
    model: str = "claude-sonnet-4-6"
    base_url: str | None = None
    chunk_size: int = 10
    max_context_fraction: float = 0.8
    vision_mode: Literal["auto", "text", "vision"] = "auto"


class ChaptersConfig(BaseModel):
    enabled: bool = True
    breakpoint_threshold: float = 0.85
    min_chapter_duration: float = 30.0


class OutputConfig(BaseModel):
    format: Literal["markdown", "html", "json"] = "markdown"
    path: str = "./output"
    images: Literal["files", "inline"] = "files"


class PipelineConfig(BaseModel):
    batch_size: int = 100
    cache_dir: str = ".cache"
    llm_concurrency: int = 4  # parallel map chunks per chapter


class Config(BaseModel):
    profile: Profile = "full"
    frames: FramesConfig = Field(default_factory=FramesConfig)
    transcript: TranscriptConfig = Field(default_factory=TranscriptConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    summarizer: SummarizerConfig = Field(default_factory=SummarizerConfig)
    chapters: ChaptersConfig = Field(default_factory=ChaptersConfig)
    goal: str = "comprehensive summary"
    output: OutputConfig = Field(default_factory=OutputConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)

    # Runtime flags — set by CLI, never written to YAML
    preflight: bool = False
    no_cache: bool = False
    redo_stages: set[str] = Field(default_factory=set)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls.model_validate(data)

    @classmethod
    def find_and_load(cls, explicit_path: Path | None = None) -> tuple["Config", Path | None]:
        """Find a config file and load it. Returns (config, path_used).

        Search order: explicit_path → DEFAULT_CONFIG_PATHS → simple defaults.
        """
        if explicit_path is not None:
            if explicit_path.exists():
                return cls.from_yaml(explicit_path), explicit_path
            raise FileNotFoundError(f"Config file not found: {explicit_path}")

        for path in DEFAULT_CONFIG_PATHS:
            if path.exists():
                return cls.from_yaml(path), path

        # No config found — use simple profile defaults
        return cls(profile="simple", storage=StorageConfig(enabled=False)), None

    def apply_local_preset(self) -> None:
        """--local flag: use transformers for VLM, Ollama for summarizer."""
        self.vlm.backend = "transformers"
        self.vlm.model = "Qwen/Qwen2.5-VL-3B-Instruct"
        self.summarizer.backend = "openai_compat"
        if self.summarizer.base_url is None:
            self.summarizer.base_url = "http://localhost:11434/v1"
        if self.summarizer.model == "claude-sonnet-4-6":
            self.summarizer.model = "qwen2.5:7b"

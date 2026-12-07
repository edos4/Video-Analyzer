"""Typer CLI for video-analyzer."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(
    help="video-analyzer — AI-powered video analysis pipeline.",
    no_args_is_help=True,
)

_VALID_REDO_STAGES = {"frames", "transcript", "vlm", "embeddings"}


def _load_config(config_path: Optional[Path], overrides: dict) -> "Config":
    from video_analyzer.config import Config

    cfg, found_at = Config.find_and_load(config_path)

    if found_at is None and config_path is None:
        typer.echo(
            typer.style(
                "  No config found — using simple defaults. "
                "Run `video-analyzer setup` to configure.",
                fg=typer.colors.YELLOW,
            )
        )

    for key, val in overrides.items():
        if val is not None:
            setattr(cfg, key, val)
    return cfg


@app.command()
def run(
    source: str = typer.Argument(..., help="YouTube URL or local video file path"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output directory"),
    goal: Optional[str] = typer.Option(None, "--goal", "-g", help="What you want from the video"),
    profile: Optional[str] = typer.Option(None, "--profile", "-p", help="Override profile: simple|standard|full"),
    local: bool = typer.Option(False, "--local", help="Use local models (transformers VLM + Ollama LLM)"),
    preflight: bool = typer.Option(False, "--preflight", help="Dry-run: estimate cost, no LLM calls"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass all cached stages"),
    redo: Optional[str] = typer.Option(
        None, "--redo",
        help="Re-run specific cached stages (comma-separated): frames,transcript,vlm,embeddings",
    ),
    no_vlm: bool = typer.Option(False, "--no-vlm", help="Skip VLM frame descriptions"),
    format: Optional[str] = typer.Option(None, "--format", "-f", help="Output format: markdown|html|json"),
):
    """Analyze a video: extract frames, transcribe, describe, embed, and summarize."""
    from video_analyzer.pipeline import run as pipeline_run
    from video_analyzer.utils import normalize_youtube_url, is_youtube_url

    if is_youtube_url(source):
        source = normalize_youtube_url(source)

    overrides: dict = {}
    if goal:
        overrides["goal"] = goal

    cfg = _load_config(config, overrides)

    if output:
        cfg.output.path = output
    if format:
        cfg.output.format = format  # type: ignore[assignment]
    if profile:
        if profile not in ("simple", "standard", "full"):
            typer.echo(f"Unknown profile '{profile}'. Choose: simple, standard, full", err=True)
            raise typer.Exit(1)
        cfg.profile = profile  # type: ignore[assignment]
    if local:
        cfg.apply_local_preset()
    if no_vlm:
        cfg.vlm.enabled = False
    if redo:
        stages = {s.strip() for s in redo.split(",")}
        unknown = stages - _VALID_REDO_STAGES
        if unknown:
            typer.echo(
                f"Unknown stage(s) for --redo: {', '.join(sorted(unknown))}. "
                f"Valid: {', '.join(sorted(_VALID_REDO_STAGES))}",
                err=True,
            )
            raise typer.Exit(1)
        cfg.redo_stages = stages

    cfg.preflight = preflight
    cfg.no_cache = no_cache

    pipeline_run(cfg, source)


@app.command()
def setup(
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Where to write the config file"),
):
    """Interactive setup wizard — configure a profile and verify your environment."""
    from video_analyzer.setup_wizard import run_wizard
    run_wizard(output_path=output)


@app.command()
def query(
    db_path: str = typer.Argument(..., help="Path to output directory or its store/ subdirectory"),
    question: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results to return"),
    context: int = typer.Option(2, "--context", "-c", help="Adjacent frames to expand each result"),
    answer: bool = typer.Option(False, "--answer", "-a", help="Have the configured LLM answer the question, not just list frames"),
    config: Optional[Path] = typer.Option(None, "--config", help="YAML config (used for --answer's LLM)"),
):
    """Semantic search over a stored video analysis (requires full profile)."""
    from pathlib import Path
    from video_analyzer.store.retriever import Retriever

    store_path = Path(db_path)
    # Accept either the output dir or the store/ subdir directly
    if (store_path / "store").exists():
        store_path = store_path / "store"

    retriever = Retriever(store_path, context_window=context)

    if answer:
        from video_analyzer.summarizer.base import build_llm
        cfg = _load_config(config, {})
        answer_text, groups = retriever.answer(question, build_llm(cfg), top_k=top_k)
        typer.echo(f'\nQ: {question}\n')
        typer.echo(answer_text)
        if groups:
            typer.echo(typer.style("\nSources:", fg=typer.colors.BRIGHT_BLACK))
            for group in groups:
                match = next((r for r in group if r.score > 0), group[0])
                typer.echo(typer.style(
                    f"  {match.video_title} @ {match.timestamp:.1f}s (score {match.score:.3f})",
                    fg=typer.colors.BRIGHT_BLACK,
                ))
        return

    groups = retriever.query_with_context(question, top_k=top_k)

    if not groups:
        typer.echo("No results found.")
        raise typer.Exit(1)

    typer.echo(f'\nResults for: "{question}"\n')
    for i, group in enumerate(groups, 1):
        match = next((r for r in group if r.score > 0), group[0])
        typer.echo(f"[{i}] {match.video_title}  @{match.timestamp:.1f}s  (score: {match.score:.3f})")
        for r in group:
            marker = "★" if r.frame_idx == match.frame_idx else " "
            typer.echo(f"  {marker} [{r.timestamp:.1f}s] {r.description or '(no description)'}")
            if r.transcript:
                snippet = r.transcript[:120].replace("\n", " ")
                typer.echo(f"      {snippet}{'…' if len(r.transcript) > 120 else ''}")
        typer.echo("")


# ------------------------------------------------------------------ #
# check command — quick dependency + config health check
# ------------------------------------------------------------------ #

@app.command()
def check(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config file"),
):
    """Check dependencies and configuration without running a full setup wizard."""
    cfg = _load_config(config, {})
    _run_setup_checks(cfg)


def _check(label: str, ok: bool, fix: str = "") -> bool:
    icon = typer.style("[✓]", fg=typer.colors.GREEN) if ok else typer.style("[ ]", fg=typer.colors.RED)
    typer.echo(f"  {icon} {label}")
    if not ok and fix:
        for line in fix.strip().splitlines():
            typer.echo(typer.style(f"        {line}", fg=typer.colors.BRIGHT_BLACK))
    return ok


def _run_setup_checks(cfg: "Config") -> None:  # noqa: F821
    import importlib
    import shutil

    all_ok = True

    typer.echo(f"\nProfile: {typer.style(cfg.profile, bold=True)}\n")

    # Python deps
    base_required = [
        "cv2", "yt_dlp", "imagehash", "faster_whisper",
        "youtube_transcript_api", "openai", "anthropic",
        "jinja2", "pydantic", "tiktoken", "tenacity",
    ]
    missing = [m for m in base_required if not _can_import(m)]
    ok = not missing
    all_ok = all_ok and ok
    _check(
        "Core packages installed" if ok else f"Missing: {', '.join(missing)}",
        ok,
        "pip install video-analyzer" if not ok else "",
    )

    if cfg.profile in ("standard", "full"):
        std_required = ["torch", "transformers", "scenedetect"]
        missing_std = [m for m in std_required if not _can_import(m)]
        ok_std = not missing_std
        all_ok = all_ok and ok_std
        _check(
            "Standard packages installed" if ok_std else f"Missing: {', '.join(missing_std)}",
            ok_std,
            "pip install 'video-analyzer[standard]'" if not ok_std else "",
        )

    if cfg.profile == "full":
        full_required = ["FlagEmbedding", "sentence_transformers", "lancedb"]
        missing_full = [m for m in full_required if not _can_import(m)]
        ok_full = not missing_full
        all_ok = all_ok and ok_full
        _check(
            "Full packages installed" if ok_full else f"Missing: {', '.join(missing_full)}",
            ok_full,
            "pip install 'video-analyzer[full]'" if not ok_full else "",
        )

    # Device — torch is only required for the torch-backed stages (VLM via
    # transformers, embeddings), which live in the standard/full profiles.
    needs_torch = cfg.profile in ("standard", "full") or cfg.vlm.backend == "transformers"
    try:
        import torch
        from video_analyzer.utils import get_device
        device = get_device()
        _check(f"Device: {device}", True)
    except Exception:
        if needs_torch:
            _check("torch not available", False, "pip install 'video-analyzer[standard]'")
            all_ok = False
        else:
            _check("torch not required for this profile", True)

    # ffmpeg
    has_ffmpeg = shutil.which("ffmpeg") is not None
    if not has_ffmpeg:
        try:
            import static_ffmpeg
            static_ffmpeg.add_paths()
            has_ffmpeg = shutil.which("ffmpeg") is not None
        except ImportError:
            pass
    all_ok = all_ok and has_ffmpeg
    _check("ffmpeg", has_ffmpeg, "pip install static-ffmpeg")

    # Summarizer
    typer.echo(f"\nSummarizer: {cfg.summarizer.backend} / {cfg.summarizer.model}")
    import os
    if cfg.summarizer.backend == "anthropic":
        has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
        all_ok = all_ok and has_key
        _check("ANTHROPIC_API_KEY set", has_key, "export ANTHROPIC_API_KEY=sk-ant-...")
    elif cfg.summarizer.backend == "claude_code":
        has_claude = shutil.which("claude") is not None
        all_ok = all_ok and has_claude
        _check("claude CLI available", has_claude, "Install Claude Code: https://claude.ai/code")
    elif cfg.summarizer.backend == "command_code":
        has_cc = any(
            shutil.which(name) for name in ("commandcode", "cmd", "command-code", "cmdc")
        )
        all_ok = all_ok and has_cc
        _check(
            "commandcode CLI available", has_cc,
            "Install Command Code: https://commandcode.ai/docs",
        )
    elif cfg.summarizer.backend == "openai_compat":
        try:
            import urllib.request
            urllib.request.urlopen(cfg.summarizer.base_url or "http://localhost:11434/v1", timeout=2)
            _check("Summarizer endpoint reachable", True)
        except Exception:
            all_ok = False
            _check("Summarizer endpoint unreachable", False, "ollama serve")

    # VLM (standard / full only)
    if cfg.profile in ("standard", "full") and cfg.vlm.enabled:
        typer.echo(f"\nVLM: {cfg.vlm.backend} / {cfg.vlm.model}")
        if cfg.vlm.backend == "openai_compat":
            try:
                import urllib.request
                urllib.request.urlopen(cfg.vlm.base_url, timeout=2)
                _check("VLM endpoint reachable", True)
            except Exception:
                all_ok = False
                _check("VLM endpoint unreachable", False, f"ollama pull {cfg.vlm.model}")
        elif cfg.vlm.backend == "anthropic":
            has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
            all_ok = all_ok and has_key
            _check("ANTHROPIC_API_KEY set", has_key)

    typer.echo("")
    if all_ok:
        typer.echo(typer.style("  All checks passed.", fg=typer.colors.GREEN, bold=True))
        raise typer.Exit(0)
    else:
        typer.echo(typer.style("  Some checks failed — fix the above before running.", fg=typer.colors.RED))
        raise typer.Exit(1)


def _can_import(module: str) -> bool:
    import importlib
    try:
        importlib.import_module(module)
        return True
    except ImportError:
        return False

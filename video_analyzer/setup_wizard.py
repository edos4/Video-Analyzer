"""Interactive setup wizard — generates a config.yaml and optionally pre-downloads models."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import typer
import yaml

_PROFILES = {
    "simple": "transcript → AI summary  (API key only, ~30 s/video)",
    "standard": "  + visual frame analysis via VLM  (~2–5 min/video, requires Ollama or VLM API)",
    "full": "  + semantic search / RAG  (~5–15 min + ~1.5 GB model download)",
}

_SUMMARIZER_BACKENDS = {
    "anthropic": "Claude API  (claude-sonnet-4-6 by default)",
    "claude_code": "Claude Code session  (no API key needed — uses your existing `claude` auth)",
    "command_code": "Command Code session  (no API key needed — uses your existing `commandcode` auth)",
    "openai_compat": "OpenAI-compatible endpoint  (OpenAI, Ollama, etc.)",
}

_VLM_BACKENDS = {
    "openai_compat": "Ollama  (recommended: qwen2.5-vl:7b — free, local)",
    "anthropic": "Claude Vision API  (uses ANTHROPIC_API_KEY, billed per image)",
    "transformers": "HuggingFace transformers  (no Ollama needed, heavier GPU/RAM use)",
}


def _header(text: str) -> None:
    typer.echo(f"\n{typer.style(text, bold=True)}")


def _hint(text: str) -> None:
    typer.echo(typer.style(f"  {text}", fg=typer.colors.BRIGHT_BLACK))


def _ok(text: str) -> None:
    typer.echo(typer.style(f"  ✓ {text}", fg=typer.colors.GREEN))


def _warn(text: str) -> None:
    typer.echo(typer.style(f"  ! {text}", fg=typer.colors.YELLOW))


def _choose(prompt: str, options: dict[str, str], default: str | None = None) -> str:
    """Numbered menu — returns the chosen key."""
    keys = list(options)
    typer.echo("")
    for i, (key, desc) in enumerate(options.items(), 1):
        marker = typer.style(f"  {i})", bold=True)
        name = typer.style(f"{key}", fg=typer.colors.CYAN)
        default_tag = typer.style(" (default)", fg=typer.colors.BRIGHT_BLACK) if key == default else ""
        typer.echo(f"{marker} {name}{default_tag}  {desc}")
    while True:
        default_num = str(keys.index(default) + 1) if default else None
        raw = typer.prompt(f"\n{prompt}", default=default_num or "")
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(keys):
                return keys[idx]
        except ValueError:
            pass
        typer.echo(f"  Enter a number 1–{len(keys)}")


_EXTRA_DEPS: dict[str, tuple[str, list[str]]] = {
    # profile → (pip extra name, required importable modules)
    "standard": ("standard", ["torch", "transformers"]),
    "full":     ("full",     ["torch", "transformers", "FlagEmbedding", "lancedb"]),
}


def _can_import(module: str) -> bool:
    import importlib
    try:
        importlib.import_module(module)
        return True
    except ImportError:
        return False


def _check_profile_deps(profile: str) -> bool:
    """Return True if all required packages for this profile are installed."""
    if profile not in _EXTRA_DEPS:
        return True
    extra, modules = _EXTRA_DEPS[profile]
    missing = [m for m in modules if not _can_import(m)]
    if missing:
        _warn(f"Missing packages for '{profile}' profile: {', '.join(missing)}")
        _hint(f"pip install 'video-analyzer[{extra}]'")
        return False
    return True


def _check_key_in_env(var: str) -> bool:
    return bool(os.environ.get(var))


def _check_ollama(base_url: str) -> bool:
    try:
        import urllib.request
        base = base_url.rstrip("/v1").rstrip("/")
        urllib.request.urlopen(f"{base}/api/tags", timeout=2)
        return True
    except Exception:
        return False


def _check_claude_cli() -> bool:
    import shutil
    return shutil.which("claude") is not None


def _check_commandcode_cli() -> bool:
    import shutil
    return any(shutil.which(name) for name in ("commandcode", "cmd", "command-code", "cmdc"))


def _build_config_dict(answers: dict) -> dict:
    """Convert wizard answers into a config dict ready for YAML serialisation."""
    profile = answers["profile"]

    cfg: dict = {
        "profile": profile,
        "goal": "comprehensive summary",
        "transcript": {
            "providers": ["youtube_captions", "whisper"],
            "whisper_model": "base",
        },
        "summarizer": {
            "backend": answers["summarizer_backend"],
            "model": answers["summarizer_model"],
            "vision_mode": "auto",
        },
        "output": {
            "format": "markdown",
            "path": "./output",
        },
    }

    if answers["summarizer_backend"] == "openai_compat":
        cfg["summarizer"]["base_url"] = answers.get("summarizer_base_url", "http://localhost:11434/v1")

    if profile in ("standard", "full"):
        cfg["vlm"] = {
            "enabled": True,
            "backend": answers["vlm_backend"],
            "model": answers["vlm_model"],
        }
        if answers["vlm_backend"] == "openai_compat":
            cfg["vlm"]["base_url"] = answers.get("vlm_base_url", "http://localhost:11434/v1")
    else:
        cfg["vlm"] = {"enabled": False}

    if profile == "full":
        cfg["embeddings"] = {
            "image_encoder": "siglip2",
            "text_encoder": "bge-m3",
        }
        cfg["storage"] = {"enabled": True, "backend": "lancedb"}
    else:
        cfg["storage"] = {"enabled": False}

    return cfg


def _write_config(path: Path, cfg_dict: dict, profile: str) -> None:
    header = "\n".join([
        "# video-analyzer configuration",
        f"# Profile: {profile}  —  generated by `video-analyzer setup`",
        "# Edit freely. Run `video-analyzer setup` again to regenerate.",
        "# Full reference: https://github.com/anthropics/video-analyzer",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + yaml.dump(cfg_dict, default_flow_style=False, sort_keys=False))


def _download_models(profile: str, image_enc: str = "siglip2", text_enc: str = "bge-m3") -> None:
    """Download embedding models by instantiating and loading them (uses HF cache)."""
    if profile != "full":
        return

    _header("Downloading models")
    typer.echo("  Models are cached by HuggingFace — safe to re-run.\n")

    try:
        from video_analyzer.embeddings.image import SigLIP2Encoder, CLIPEncoder
        enc_cls = SigLIP2Encoder if image_enc == "siglip2" else CLIPEncoder
        typer.echo(f"  Downloading {image_enc}  (~400 MB)...")
        enc_cls()._load()
        _ok(f"{image_enc} ready")
    except Exception as e:
        _warn(f"Image encoder download failed: {e}")

    try:
        from video_analyzer.embeddings.text import BGEM3Encoder, SentenceTransformerEncoder
        txt_cls = BGEM3Encoder if text_enc == "bge-m3" else SentenceTransformerEncoder
        typer.echo(f"  Downloading {text_enc}  (~1.2 GB)...")
        txt_cls()._load()
        _ok(f"{text_enc} ready")
    except Exception as e:
        _warn(f"Text encoder download failed: {e}")


def run_wizard(output_path: Path | None = None) -> Path:
    """Run the interactive setup wizard. Returns the path to the written config."""
    typer.echo("\n" + typer.style("╔══════════════════════════════════╗", fg=typer.colors.CYAN))
    typer.echo(typer.style("║   video-analyzer  ·  setup wizard ║", fg=typer.colors.CYAN, bold=True))
    typer.echo(typer.style("╚══════════════════════════════════╝", fg=typer.colors.CYAN))
    typer.echo("")
    typer.echo("This wizard will create a config file and verify your setup.")
    typer.echo("You can re-run it at any time with: video-analyzer setup")

    answers: dict = {}

    # ── Profile ──────────────────────────────────────────────────────────────
    _header("Step 1 · Choose a profile")
    _hint("Not sure? Start with 'simple' — you can always upgrade later.")
    answers["profile"] = _choose("Profile", _PROFILES, default="simple")
    profile = answers["profile"]

    # Check that the required package extras are installed for this profile
    if not _check_profile_deps(profile):
        typer.echo("")
        typer.echo("  Install the missing packages then re-run: video-analyzer setup")
        raise typer.Exit(1)

    # ── Summarizer ───────────────────────────────────────────────────────────
    _header("Step 2 · Summarizer (generates the final summary)")
    answers["summarizer_backend"] = _choose("Backend", _SUMMARIZER_BACKENDS, default="anthropic")
    backend = answers["summarizer_backend"]

    if backend == "anthropic":
        answers["summarizer_model"] = typer.prompt(
            "\n  Model", default="claude-sonnet-4-6"
        )
        if _check_key_in_env("ANTHROPIC_API_KEY"):
            _ok("ANTHROPIC_API_KEY found in environment")
        else:
            _warn("ANTHROPIC_API_KEY not set. Add it before running:")
            _hint("export ANTHROPIC_API_KEY=sk-ant-...")

    elif backend == "claude_code":
        answers["summarizer_model"] = "claude-sonnet-4-6"
        if _check_claude_cli():
            _ok("claude CLI found")
        else:
            _warn("claude CLI not found. Install Claude Code: https://claude.ai/code")

    elif backend == "command_code":
        answers["summarizer_model"] = "claude-sonnet-4-6"
        if _check_commandcode_cli():
            _ok("commandcode CLI found")
        else:
            _warn("commandcode CLI not found. Install Command Code: https://commandcode.ai/docs")

    else:  # openai_compat
        answers["summarizer_base_url"] = typer.prompt(
            "\n  Base URL", default="http://localhost:11434/v1"
        )
        answers["summarizer_model"] = typer.prompt("  Model", default="qwen2.5:7b")
        if _check_ollama(answers["summarizer_base_url"]):
            _ok("Ollama reachable")
        else:
            _warn(f"Cannot reach {answers['summarizer_base_url']} — is Ollama running?")
            _hint("ollama serve")

    # ── VLM (standard / full only) ───────────────────────────────────────────
    if profile in ("standard", "full"):
        _header("Step 3 · Visual frame analysis (VLM)")
        _hint("Describes what's visible in each key frame before summarising.")
        answers["vlm_backend"] = _choose("VLM backend", _VLM_BACKENDS, default="openai_compat")
        vlm_backend = answers["vlm_backend"]

        if vlm_backend == "openai_compat":
            answers["vlm_base_url"] = typer.prompt(
                "\n  Ollama base URL", default="http://localhost:11434/v1"
            )
            answers["vlm_model"] = typer.prompt("  Model", default="qwen2.5-vl:7b")
            if _check_ollama(answers["vlm_base_url"]):
                _ok("Ollama reachable")
            else:
                _warn("Cannot reach Ollama — is it running with the right model pulled?")
                _hint(f"ollama pull {answers['vlm_model']}")
        elif vlm_backend == "anthropic":
            answers["vlm_model"] = typer.prompt("\n  Model", default="claude-opus-4-7")
            if not _check_key_in_env("ANTHROPIC_API_KEY"):
                _warn("ANTHROPIC_API_KEY not set — VLM calls will fail")
        else:  # transformers
            answers["vlm_model"] = typer.prompt(
                "\n  HuggingFace model ID", default="Qwen/Qwen2.5-VL-3B-Instruct"
            )
            _hint("Model will be downloaded from HuggingFace on first run (~6 GB)")
    else:
        # simple profile — no VLM
        answers["vlm_backend"] = "openai_compat"
        answers["vlm_model"] = "qwen2.5-vl:7b"

    # ── Full profile: check lancedb + offer model download ───────────────────
    if profile == "full":
        _header("Step 4 · Semantic search (RAG)")
        try:
            import lancedb  # noqa: F401
            _ok("lancedb installed")
        except ImportError:
            _warn("lancedb not installed — semantic search will be disabled")
            _hint("pip install 'video-analyzer[full]'")

        typer.echo("")
        typer.echo("  The full profile uses two embedding models:")
        typer.echo("    SigLIP2  ~400 MB  (image encoder)")
        typer.echo("    BGE-M3   ~1.2 GB  (text encoder)")
        typer.echo("  They are cached by HuggingFace and only downloaded once.")
        if typer.confirm("\n  Download models now?", default=True):
            _download_models(profile)

    # ── Write config ─────────────────────────────────────────────────────────
    _header("Writing config")

    if output_path is None:
        default_dest = Path("./video-analyzer.yaml")
        dest_str = typer.prompt(
            "  Save config to", default=str(default_dest)
        )
        output_path = Path(dest_str).expanduser()

    cfg_dict = _build_config_dict(answers)
    _write_config(output_path, cfg_dict, profile)
    _ok(f"Config written to {output_path}")

    # ── Summary ──────────────────────────────────────────────────────────────
    typer.echo("\n" + typer.style("─" * 40, fg=typer.colors.BRIGHT_BLACK))
    typer.echo(typer.style("  Setup complete!", fg=typer.colors.GREEN, bold=True))
    typer.echo(f"\n  Profile:  {typer.style(profile, bold=True)}")
    typer.echo(f"  Config:   {output_path}")
    typer.echo(f"\n  Run:  video-analyzer run <youtube-url-or-file>")
    typer.echo(typer.style("─" * 40 + "\n", fg=typer.colors.BRIGHT_BLACK))

    return output_path

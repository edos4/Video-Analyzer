"""Map-reduce summarization over chapters."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from jinja2 import Environment, FileSystemLoader, select_autoescape

from video_analyzer.models import AlignedFrame, Chapter, VideoMetadata
from video_analyzer.summarizer.base import LLM, OutputTruncated

_BUILTIN_PROMPTS = Path(__file__).parent / "prompts"


def _get_jinja_env(user_prompts_dir: Path | None = None) -> Environment:
    search_paths = []
    if user_prompts_dir and user_prompts_dir.exists():
        search_paths.append(str(user_prompts_dir))
    search_paths.append(str(_BUILTIN_PROMPTS))
    return Environment(
        loader=FileSystemLoader(search_paths),
        autoescape=select_autoescape([]),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def _count_tokens(text: str) -> int:
    import tiktoken
    if not hasattr(_count_tokens, "_enc"):
        _count_tokens._enc = tiktoken.get_encoding("cl100k_base")
    return len(_count_tokens._enc.encode(text))


def _render(env: Environment, template_name: str, **kwargs: object) -> str:
    return env.get_template(template_name).render(**kwargs)


# --------------------------------------------------------------------------- #
# Map-output cache
# --------------------------------------------------------------------------- #

def _cache_path(cache_dir: Path, stage: str, key: str) -> Path:
    digest = hashlib.sha256(key.encode()).hexdigest()[:24]
    return cache_dir / f"llm_{stage}_{digest}.txt"


def _cache_get(cache_dir: Path | None, stage: str, key: str) -> str | None:
    if cache_dir is None:
        return None
    path = _cache_path(cache_dir, stage, key)
    if path.exists():
        return path.read_text(encoding="utf-8")
    return None


def _cache_put(cache_dir: Path | None, stage: str, key: str, value: str) -> None:
    if cache_dir is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    _cache_path(cache_dir, stage, key).write_text(value, encoding="utf-8")


@dataclass
class ChapterSummary:
    title: str | None
    summary: str
    start_time: float
    end_time: float


def _split_chunks(frames: list[AlignedFrame], chunk_size: int) -> list[list[AlignedFrame]]:
    return [frames[i:i + chunk_size] for i in range(0, len(frames), chunk_size)]


def _map_chunk(
    frames: list[AlignedFrame],
    goal: str,
    llm: LLM,
    env: Environment,
    max_input_tokens: int,
    use_vision: bool,
    cache_dir: Path | None = None,
) -> str:
    """Extract from one chunk. Splits on oversized input or truncated output."""
    prompt = _render(env, "map_extract.j2", frames=frames, goal=goal, use_vision=use_vision)

    # Oversized prompt: split the chunk and map each half.
    if _count_tokens(prompt) > max_input_tokens and len(frames) > 1:
        mid = len(frames) // 2
        left = _map_chunk(frames[:mid], goal, llm, env, max_input_tokens, use_vision, cache_dir)
        right = _map_chunk(frames[mid:], goal, llm, env, max_input_tokens, use_vision, cache_dir)
        return left + "\n\n" + right

    cached = _cache_get(cache_dir, "map", prompt)
    if cached is not None:
        return cached

    try:
        if use_vision:
            images = [af.frame.decoded_image for af in frames]
            labels = [f"Frame at {af.frame.timestamp:.1f}s" for af in frames]
            out = llm.complete_with_images(prompt, images, labels=labels)
        else:
            out = llm.complete(prompt)
    except OutputTruncated:
        # Output hit the token ceiling. Split the chunk and map each half so
        # the extraction is complete instead of silently cut off.
        if len(frames) <= 1:
            raise
        mid = len(frames) // 2
        left = _map_chunk(frames[:mid], goal, llm, env, max_input_tokens, use_vision, cache_dir)
        right = _map_chunk(frames[mid:], goal, llm, env, max_input_tokens, use_vision, cache_dir)
        out = left + "\n\n" + right

    _cache_put(cache_dir, "map", prompt, out)
    return out


def _name_chapter(chapter: Chapter, llm: LLM, env: Environment, cache_dir: Path | None) -> str:
    transcript_text = " ".join(seg.text for af in chapter.frames for seg in af.segments)
    prompt = _render(env, "chapter_name.j2", transcript_text=transcript_text)
    cached = _cache_get(cache_dir, "name", prompt)
    if cached is not None:
        return cached
    name = llm.complete(prompt).strip().strip('"\'')
    _cache_put(cache_dir, "name", prompt, name)
    return name


def _chapter_reduce(
    extractions: list[str],
    goal: str,
    title: str | None,
    start_time: float,
    end_time: float,
    llm: LLM,
    env: Environment,
    max_input_tokens: int,
    cache_dir: Path | None,
    warnings: list[str],
) -> str:
    """Reduce a chapter's extractions, splitting hierarchically if too large."""
    prompt = _render(
        env, "chapter_reduce.j2",
        goal=goal, chapter_title=title,
        start_time=start_time, end_time=end_time,
        extractions=extractions,
    )

    if _count_tokens(prompt) > max_input_tokens:
        if len(extractions) <= 1:
            warnings.append(
                f"Chapter '{title or 'Untitled'}' reduce prompt exceeds the context "
                f"limit even after splitting; using the raw extraction."
            )
            return "\n\n".join(extractions)
        # Hierarchical reduce: summarise halves first, then combine.
        mid = len(extractions) // 2
        left = _chapter_reduce(
            extractions[:mid], goal, title, start_time, end_time,
            llm, env, max_input_tokens, cache_dir, warnings,
        )
        right = _chapter_reduce(
            extractions[mid:], goal, title, start_time, end_time,
            llm, env, max_input_tokens, cache_dir, warnings,
        )
        combined_prompt = _render(
            env, "chapter_reduce.j2",
            goal=goal, chapter_title=title,
            start_time=start_time, end_time=end_time,
            extractions=[left, right],
        )
        if _count_tokens(combined_prompt) > max_input_tokens:
            return left + "\n\n" + right
        return llm.complete(combined_prompt)

    cached = _cache_get(cache_dir, "chreduce", prompt)
    if cached is not None:
        return cached
    out = llm.complete(prompt)
    _cache_put(cache_dir, "chreduce", prompt, out)
    return out


def map_reduce(
    chapters: list[Chapter],
    llm: LLM,
    metadata: VideoMetadata,
    goal: str = "comprehensive summary",
    chunk_size: int = 10,
    max_context_fraction: float = 0.8,
    model_context_tokens: int = 200_000,
    use_vision: bool = False,
    user_prompts_dir: Path | None = None,
    progress_cb: Callable[[str], None] | None = None,
    cache_dir: Path | None = None,
    max_workers: int = 4,
    warnings: list[str] | None = None,
) -> tuple[list[ChapterSummary], str]:
    """Run map-reduce summarization. Returns (chapter_summaries, final_summary_text).

    Map outputs are cached (keyed by rendered prompt) so a crash mid-run does
    not lose completed work, and each chapter's chunks run in a thread pool
    since they are independent. Oversized reduce prompts are split
    hierarchically (with a warning) instead of silently concatenating.
    """
    env = _get_jinja_env(user_prompts_dir)
    max_input_tokens = int(model_context_tokens * max_context_fraction)
    warnings = warnings if warnings is not None else []

    chapter_summaries: list[ChapterSummary] = []

    for ch_idx, chapter in enumerate(chapters):
        if progress_cb:
            progress_cb(f"Chapter {ch_idx + 1}/{len(chapters)}: map phase")

        title = chapter.title
        if not title and chapter.frames:
            title = _name_chapter(chapter, llm, env, cache_dir)
            chapter.title = title

        chunks = _split_chunks(chapter.frames, chunk_size)

        def _run(chunk: list[AlignedFrame]) -> str:
            return _map_chunk(
                chunk, goal, llm, env, max_input_tokens, use_vision, cache_dir,
            )

        if max_workers > 1 and len(chunks) > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                extractions = list(pool.map(_run, chunks))
        else:
            extractions = [_run(c) for c in chunks]

        if progress_cb:
            progress_cb(f"Chapter {ch_idx + 1}/{len(chapters)}: reduce phase")

        chapter_summary = _chapter_reduce(
            extractions, goal, title, chapter.start_time, chapter.end_time,
            llm, env, max_input_tokens, cache_dir, warnings,
        )

        chapter_summaries.append(ChapterSummary(
            title=title, summary=chapter_summary,
            start_time=chapter.start_time, end_time=chapter.end_time,
        ))

    if progress_cb:
        progress_cb("Final reduce")

    final_summary = _final_reduce(
        chapter_summaries, goal, metadata, llm, env, max_input_tokens, cache_dir, warnings,
    )

    return chapter_summaries, final_summary


def _final_reduce(
    chapter_summaries: list[ChapterSummary],
    goal: str,
    metadata: VideoMetadata,
    llm: LLM,
    env: Environment,
    max_input_tokens: int,
    cache_dir: Path | None,
    warnings: list[str],
) -> str:
    """Combine chapter summaries, reducing hierarchically if the prompt overflows."""
    if not chapter_summaries:
        return ""

    prompt = _render(
        env, "final_reduce.j2",
        goal=goal, title=metadata.title,
        duration=metadata.duration, chapters=chapter_summaries,
    )

    if _count_tokens(prompt) > max_input_tokens:
        if len(chapter_summaries) <= 1:
            warnings.append(
                "Final reduce prompt exceeds the context limit; using the "
                "chapter summary directly."
            )
            return chapter_summaries[0].summary
        warnings.append(
            "Final reduce prompt exceeded the context limit; reducing chapter "
            "summaries hierarchically."
        )
        mid = len(chapter_summaries) // 2
        left = _final_reduce(
            chapter_summaries[:mid], goal, metadata, llm, env, max_input_tokens, cache_dir, warnings,
        )
        right = _final_reduce(
            chapter_summaries[mid:], goal, metadata, llm, env, max_input_tokens, cache_dir, warnings,
        )
        synthetic = [
            ChapterSummary(title="Part 1", summary=left, start_time=0.0, end_time=0.0),
            ChapterSummary(title="Part 2", summary=right, start_time=0.0, end_time=0.0),
        ]
        return _final_reduce(
            synthetic, goal, metadata, llm, env, max_input_tokens, cache_dir, warnings,
        )

    cached = _cache_get(cache_dir, "final", prompt)
    if cached is not None:
        return cached
    out = llm.complete(prompt)
    _cache_put(cache_dir, "final", prompt, out)
    return out

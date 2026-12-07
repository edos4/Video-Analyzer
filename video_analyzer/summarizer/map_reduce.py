"""Map-reduce summarization over chapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape

from video_analyzer.models import AlignedFrame, Chapter, VideoMetadata
from video_analyzer.summarizer.base import LLM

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
    max_tokens: int,
    use_vision: bool,
) -> str:
    prompt = _render(env, "map_extract.j2", frames=frames, goal=goal, use_vision=use_vision)

    if _count_tokens(prompt) > max_tokens:
        mid = len(frames) // 2
        left = _map_chunk(frames[:mid], goal, llm, env, max_tokens, use_vision)
        right = _map_chunk(frames[mid:], goal, llm, env, max_tokens, use_vision)
        return left + "\n\n" + right

    if use_vision:
        images = [af.frame.decoded_image for af in frames]
        labels = [f"Frame at {af.frame.timestamp:.1f}s" for af in frames]
        return llm.complete_with_images(prompt, images, labels=labels)

    return llm.complete(prompt)


def _name_chapter(chapter: Chapter, llm: LLM, env: Environment) -> str:
    transcript_text = " ".join(seg.text for af in chapter.frames for seg in af.segments)
    prompt = _render(env, "chapter_name.j2", transcript_text=transcript_text)
    return llm.complete(prompt).strip().strip('"\'')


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
) -> tuple[list[ChapterSummary], str]:
    """Run map-reduce summarization. Returns (chapter_summaries, final_summary_text)."""
    env = _get_jinja_env(user_prompts_dir)
    max_tokens = int(model_context_tokens * max_context_fraction)

    chapter_summaries: list[ChapterSummary] = []

    for ch_idx, chapter in enumerate(chapters):
        if progress_cb:
            progress_cb(f"Chapter {ch_idx + 1}/{len(chapters)}: map phase")

        title = chapter.title
        if not title and chapter.frames:
            title = _name_chapter(chapter, llm, env)
            chapter.title = title

        chunks = _split_chunks(chapter.frames, chunk_size)
        extractions: list[str] = []
        for i, chunk in enumerate(chunks):
            if progress_cb:
                progress_cb(f"  chunk {i + 1}/{len(chunks)}")
            extractions.append(_map_chunk(chunk, goal, llm, env, max_tokens, use_vision))

        if progress_cb:
            progress_cb(f"Chapter {ch_idx + 1}/{len(chapters)}: reduce phase")

        reduce_prompt = _render(
            env, "chapter_reduce.j2",
            goal=goal, chapter_title=title,
            start_time=chapter.start_time, end_time=chapter.end_time,
            extractions=extractions,
        )
        if _count_tokens(reduce_prompt) > max_tokens:
            chapter_summary = "\n\n".join(extractions)
        else:
            chapter_summary = llm.complete(reduce_prompt)

        chapter_summaries.append(ChapterSummary(
            title=title, summary=chapter_summary,
            start_time=chapter.start_time, end_time=chapter.end_time,
        ))

    if progress_cb:
        progress_cb("Final reduce")

    final_prompt = _render(
        env, "final_reduce.j2",
        goal=goal, title=metadata.title,
        duration=metadata.duration, chapters=chapter_summaries,
    )
    if _count_tokens(final_prompt) > max_tokens:
        final_summary = "\n\n".join(
            f"## {cs.title or 'Chapter'}\n{cs.summary}" for cs in chapter_summaries
        )
    else:
        final_summary = llm.complete(final_prompt)

    return chapter_summaries, final_summary

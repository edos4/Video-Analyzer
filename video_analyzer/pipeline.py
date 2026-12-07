"""Top-level pipeline orchestration."""

from __future__ import annotations

import warnings as _warnings
from pathlib import Path
from typing import Callable

from video_analyzer.config import Config
from video_analyzer.models import (
    AlignedFrame,
    Chapter,
    KeyFrame,
    PipelineWarnings,
    VideoMetadata,
)
from video_analyzer.utils import (
    cache_load,
    cache_save,
    get_processing_resolution,
    is_youtube_url,
    normalize_youtube_url,
    sanitize_title,
)


def run(
    config: Config,
    source: str,
    progress_cb: Callable[[str], None] | None = None,
) -> Path:
    """Run the full pipeline. Returns path to the output directory."""
    warn = PipelineWarnings()

    def log(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)
        else:
            print(msg)

    # ------------------------------------------------------------------ #
    # 1. Ingestion
    # ------------------------------------------------------------------ #
    output_root = Path(config.output.path)

    if is_youtube_url(source):
        from video_analyzer.ingestion.downloader import download_youtube
        log("Downloading video…")
        cache_dir_tmp = output_root / ".dl_cache"
        video_path, metadata = download_youtube(source, cache_dir_tmp)
    else:
        from video_analyzer.ingestion.loader import load_video, metadata_from_local
        video_path = Path(source).expanduser()
        with load_video(video_path) as cap:
            metadata = metadata_from_local(video_path, cap)

    safe_title = sanitize_title(metadata.title)
    output_dir = output_root / safe_title
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / config.pipeline.cache_dir

    log(f"Video: {metadata.title} ({metadata.duration:.0f}s)")

    # ------------------------------------------------------------------ #
    # 2. Frame extraction
    # ------------------------------------------------------------------ #
    from video_analyzer.extraction.extractor import build_extractor
    from video_analyzer.ingestion.loader import load_video

    frames_cache_cfg = config.frames.model_dump()
    frames: list[KeyFrame] | None = None
    if not config.no_cache and "frames" not in config.redo_stages:
        frames = cache_load(cache_dir, "frames", video_path, frames_cache_cfg)

    if frames is None:
        log("Extracting frames…")
        extractor = build_extractor(config)
        with load_video(video_path) as cap:
            processing_res = (
                config.frames.processing_resolution
                or get_processing_resolution(metadata.duration, cap.long_edge)
            )
            frames = extractor.extract(
                cap,
                progress_cb=lambda i, t: log(f"  frames {i}/{t}") if i % 500 == 0 else None,
                target_long_edge=processing_res,
            )

        log(f"Extracted {len(frames)} frames")
        cache_save(cache_dir, "frames", video_path, frames_cache_cfg, frames)
    else:
        log(f"Loaded {len(frames)} frames from cache")

    # ------------------------------------------------------------------ #
    # 3. Deduplication (Phase 1: pHash; Phase 2 after embeddings)
    # ------------------------------------------------------------------ #
    from video_analyzer.extraction.deduplicator import deduplicate

    frames = deduplicate(frames, config.frames.dedup)
    log(f"After dedup: {len(frames)} frames")

    # ------------------------------------------------------------------ #
    # 4. Transcript
    # ------------------------------------------------------------------ #
    from video_analyzer.models import TranscriptSegment
    from video_analyzer.transcript.base import build_providers

    transcript: list[TranscriptSegment] = []
    transcript_cache_cfg = config.transcript.model_dump()
    transcript_provider_used: str | None = None
    transcript_provider_failures: list[tuple[str, str]] = []

    if not config.no_cache and "transcript" not in config.redo_stages:
        cached = cache_load(cache_dir, "transcript", video_path, transcript_cache_cfg)
        if cached:
            transcript, transcript_provider_used = cached if isinstance(cached, tuple) else (cached, "cached")

    if not transcript:
        providers = build_providers(config)
        if is_youtube_url(source):
            url = normalize_youtube_url(source)
        elif metadata.source_url and is_youtube_url(metadata.source_url):
            # Local file with a yt-dlp sidecar — reuse YouTube captions.
            url = normalize_youtube_url(metadata.source_url)
        else:
            url = None
        for provider in providers:
            name = type(provider).__name__
            try:
                log(f"Transcribing with {name}…")
                transcript = provider.transcribe(video_path, url=url)
                if transcript:
                    transcript_provider_used = name
                    log(f"Got {len(transcript)} transcript segments")
                    cache_save(cache_dir, "transcript", video_path, transcript_cache_cfg, (transcript, name))
                    break
            except Exception as e:
                transcript_provider_failures.append((name, str(e)))
                warn.add(f"Transcript provider {name} failed: {e}")
                log(f"  {name} failed: {e}")

    if not transcript:
        warn.add("No transcript available — proceeding with frames only")
        log("No transcript — proceeding without")

    # ------------------------------------------------------------------ #
    # 5. Alignment
    # ------------------------------------------------------------------ #
    from video_analyzer.alignment.aligner import align

    log("Aligning transcript to frames…")
    aligned: list[AlignedFrame] = align(frames, transcript)

    # ------------------------------------------------------------------ #
    # 6. VLM descriptions
    # The summarizer needs descriptions in text mode. The `full` profile also
    # needs them regardless of mode: descriptions populate the store and the
    # text embeddings, so a vision-capable summarizer must not starve RAG of
    # the only visual signal (otherwise "show me the diagram" matches nothing).
    # ------------------------------------------------------------------ #
    from video_analyzer.summarizer.base import build_llm as _build_llm_probe
    _llm_probe = _build_llm_probe(config)
    use_vision = _uses_vision(config, _llm_probe.supports_vision)
    run_vlm = _should_run_vlm(config, use_vision)

    if (
        config.profile == "full"
        and use_vision
        and not config.vlm.enabled
        and not config.preflight
    ):
        warn.add(
            "Full profile without a VLM: frame descriptions and visual text "
            "embeddings will be empty, so image queries can only match via the "
            "SigLIP image index. Enable vlm to index frames by description."
        )

    if run_vlm and not config.preflight:
        from video_analyzer.vlm.base import build_vlm

        desc_cache_cfg = {**config.vlm.model_dump(), "frame_count": len(aligned)}
        cached_descs: list[str | None] | None = None
        if not config.no_cache and "vlm" not in config.redo_stages:
            cached_descs = cache_load(cache_dir, "descriptions", video_path, desc_cache_cfg)

        if cached_descs is not None:
            for af, desc in zip(aligned, cached_descs):
                af.frame.description = desc
            log("Loaded VLM descriptions from cache")
        else:
            log(f"Running VLM ({config.vlm.backend})…")
            try:
                from tqdm import tqdm
                vlm = build_vlm(config)
                batch_size = config.pipeline.batch_size
                with tqdm(total=len(aligned), desc="VLM descriptions", unit="frame") as bar:
                    for batch_start in range(0, len(aligned), batch_size):
                        batch = aligned[batch_start:batch_start + batch_size]
                        images = [af.frame.decoded_image for af in batch]
                        try:
                            descriptions = vlm.describe_batch(images)
                            for af, desc in zip(batch, descriptions):
                                af.frame.description = desc
                        except Exception as e:
                            warn.add(f"VLM batch {batch_start}–{batch_start + len(batch)} failed: {e}")
                            log(f"  VLM batch failed: {e}")
                        bar.update(len(batch))

                descs = [af.frame.description for af in aligned]
                cache_save(cache_dir, "descriptions", video_path, desc_cache_cfg, descs)
            except Exception as e:
                warn.add(f"VLM initialization failed: {e}")
                log(f"VLM failed: {e}")

    # ------------------------------------------------------------------ #
    # 7. Embeddings  (full profile only)
    # ------------------------------------------------------------------ #
    if config.profile == "full" and not config.preflight:
        from video_analyzer.embeddings.image import build_image_encoder
        from video_analyzer.embeddings.text import build_text_encoder

        emb_cache_cfg = {**config.embeddings.model_dump(), "frame_count": len(aligned)}
        cached_embs: dict | None = None
        if not config.no_cache and "embeddings" not in config.redo_stages:
            cached_embs = cache_load(cache_dir, "embeddings", video_path, emb_cache_cfg)

        # The cache is always saved at the post-phase-1 frame count. Dedup
        # (phase 2) runs *after* the save below so it applies identically to
        # fresh and cached runs — previously the cache stored the shortened
        # list and the reload indexed the full list, raising IndexError.
        if cached_embs is not None and len(cached_embs.get("image", [])) != len(aligned):
            log("Embeddings cache size mismatch — recomputing")
            cached_embs = None

        if cached_embs is not None:
            for i, af in enumerate(aligned):
                af.image_embedding = cached_embs["image"][i]
                af.text_embedding = cached_embs["text"][i]
            log("Loaded embeddings from cache")
        else:
            # Image embeddings
            try:
                from tqdm import tqdm
                log("Computing image embeddings…")
                img_encoder = build_image_encoder(config)
                batch_size = config.pipeline.batch_size
                with tqdm(total=len(aligned), desc="Image embeddings", unit="frame") as bar:
                    for batch_start in range(0, len(aligned), batch_size):
                        batch = aligned[batch_start:batch_start + batch_size]
                        images = [af.frame.decoded_image for af in batch]
                        embs = img_encoder.encode(images)
                        for af, emb in zip(batch, embs):
                            af.image_embedding = emb
                        bar.update(len(batch))
            except Exception as e:
                warn.add(f"Image embedding failed: {e}")
                log(f"Image embedding failed: {e}")

            # Text embeddings
            try:
                from tqdm import tqdm
                log("Computing text embeddings…")
                txt_encoder = build_text_encoder(config)
                texts = []
                for af in aligned:
                    parts = []
                    if af.frame.description:
                        parts.append(af.frame.description)
                    if af.segments:
                        parts.append(" ".join(s.text for s in af.segments))
                    texts.append(" ".join(parts) if parts else "")

                batch_size = config.pipeline.batch_size
                with tqdm(total=len(aligned), desc="Text embeddings", unit="frame") as bar:
                    for batch_start in range(0, len(aligned), batch_size):
                        batch_texts = texts[batch_start:batch_start + batch_size]
                        batch_frames = aligned[batch_start:batch_start + batch_size]
                        embs = txt_encoder.encode(batch_texts)
                        for af, emb in zip(batch_frames, embs):
                            af.text_embedding = emb
                        bar.update(len(batch_frames))
            except Exception as e:
                warn.add(f"Text embedding failed: {e}")
                log(f"Text embedding failed: {e}")

            # Save full-length embeddings cache (dedup runs below, on both paths).
            cache_save(cache_dir, "embeddings", video_path, emb_cache_cfg, {
                "image": [af.image_embedding for af in aligned],
                "text": [af.text_embedding for af in aligned],
            })

        # Phase 2 dedup (embedding similarity) if gated conditions met — applied
        # to both fresh and cached embeddings so results match either way.
        if (
            config.frames.dedup.embedding_similarity
            and len(aligned) >= config.frames.dedup.embedding_min_frames
            and any(af.image_embedding is not None for af in aligned)
        ):
            import numpy as np
            from video_analyzer.extraction.deduplicator import _embedding_dedup_precomputed

            valid = [af for af in aligned if af.image_embedding is not None]
            embs = np.stack([af.image_embedding for af in valid])
            kept = _embedding_dedup_precomputed(valid, embs, config.frames.dedup.similarity_threshold)
            kept_set = {id(af) for af in kept}
            aligned = [af for af in aligned if id(af) in kept_set or af.image_embedding is None]
            log(f"Embedding dedup: {len(valid)} → {len(kept)} frames")

    # ------------------------------------------------------------------ #
    # 8. Chapter detection
    # ------------------------------------------------------------------ #
    from video_analyzer.alignment.chapters import build_chapters

    if config.chapters.enabled:
        log("Detecting chapters…")
        chapters: list[Chapter] = build_chapters(
            aligned,
            metadata,
            breakpoint_threshold=config.chapters.breakpoint_threshold,
            min_chapter_duration=config.chapters.min_chapter_duration,
        )
        log(f"Found {len(chapters)} chapters")
    else:
        # Chapters disabled: summarize the whole video as a single section.
        chapters = [Chapter(
            frames=aligned,
            start_time=aligned[0].frame.timestamp if aligned else 0.0,
            end_time=metadata.duration,
        )] if aligned else []
        log("Chapter detection disabled — treating the video as one chapter")

    # ------------------------------------------------------------------ #
    # 9. Preflight report (no LLM calls)
    # ------------------------------------------------------------------ #
    if config.preflight:
        _print_preflight(
            aligned, chapters, config, metadata,
            transcript_provider_used=transcript_provider_used,
            transcript_provider_failures=transcript_provider_failures,
            use_vision=use_vision,
        )
        return output_dir

    # ------------------------------------------------------------------ #
    # 10. Store (LanceDB)
    # ------------------------------------------------------------------ #
    if config.profile == "full" and config.storage.enabled:
        try:
            from video_analyzer.store.lancedb_store import LanceDBStore
            store_path = output_dir / "store"
            log("Upserting frames to LanceDB store…")
            store = LanceDBStore(store_path)
            video_id = metadata.video_id or sanitize_title(metadata.title)
            store.upsert(aligned, video_id, metadata.title)
            log(f"Store: {store_path}")
        except Exception as e:
            warn.add(f"LanceDB store failed: {e}")
            log(f"Store failed (non-fatal): {e}")

    # ------------------------------------------------------------------ #
    # 11. Map-reduce summarization
    # ------------------------------------------------------------------ #
    from video_analyzer.summarizer.map_reduce import map_reduce

    mode_label = "vision" if use_vision else "text"
    log(f"Summarizing ({_llm_probe.__class__.__name__}, {mode_label} mode)…")
    chapter_summaries, final_summary = map_reduce(
        chapters=chapters,
        llm=_llm_probe,
        metadata=metadata,
        goal=config.goal,
        chunk_size=config.summarizer.chunk_size,
        max_context_fraction=config.summarizer.max_context_fraction,
        use_vision=use_vision,
        progress_cb=log,
        cache_dir=None if config.no_cache else cache_dir,
        max_workers=config.pipeline.llm_concurrency,
        warnings=warn.warnings,
    )

    # ------------------------------------------------------------------ #
    # 11. Output
    # ------------------------------------------------------------------ #
    from video_analyzer.output.base import build_writer

    log(f"Writing {config.output.format} output…")
    writer = build_writer(config)
    out_file = writer.write(
        chapters=chapters,
        chapter_summaries=chapter_summaries,
        final_summary=final_summary,
        metadata=metadata,
        output_path=output_dir,
        warnings=warn.warnings,
    )
    log(f"Done! Output: {out_file}")
    return output_dir


# ------------------------------------------------------------------ #
# Stage gating helpers
# ------------------------------------------------------------------ #

def _uses_vision(config: Config, llm_supports_vision: bool) -> bool:
    """Whether frames are sent directly to the summarizer (vs. VLM text)."""
    return (
        config.summarizer.vision_mode == "vision"
        or (config.summarizer.vision_mode == "auto" and llm_supports_vision)
    )


def _should_run_vlm(config: Config, use_vision: bool) -> bool:
    """Whether the VLM describe stage runs.

    Descriptions feed the summarizer in text mode and the store/embeddings in
    the full profile, so the full profile runs the VLM even when the summarizer
    also receives the images directly.
    """
    need_descriptions = (not use_vision) or (config.profile == "full")
    return (
        config.profile in ("standard", "full")
        and config.vlm.enabled
        and need_descriptions
    )


# ------------------------------------------------------------------ #
# Preflight helpers
# ------------------------------------------------------------------ #

# USD per million tokens for known models: (input, output)
_MODEL_COSTS: dict[str, tuple[float, float]] = {
    "claude-opus-4-7":          (15.00, 75.00),
    "claude-sonnet-4-6":        (3.00,  15.00),
    "claude-haiku-4-5":         (0.80,   4.00),
    "claude-haiku-4-5-20251001": (0.80,  4.00),
    "gpt-4o":                   (2.50,  10.00),
    "gpt-4o-mini":              (0.15,   0.60),
    "gpt-4-turbo":              (10.00, 30.00),
}


def _cost_estimate(model: str, input_tokens: int, output_tokens: int) -> str | None:
    key = next((k for k in _MODEL_COSTS if model.startswith(k) or k.startswith(model)), None)
    if key is None:
        return None
    in_rate, out_rate = _MODEL_COSTS[key]
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000
    return f"~${cost:.3f}"


def _print_preflight(
    aligned: list[AlignedFrame],
    chapters: list[Chapter],
    config: Config,
    metadata: VideoMetadata,
    transcript_provider_used: str | None = None,
    transcript_provider_failures: list[tuple[str, str]] | None = None,
    use_vision: bool = False,
) -> None:
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")

    total_transcript_tokens = sum(
        len(enc.encode(s.text))
        for af in aligned
        for s in af.segments
    )
    total_desc_tokens = sum(
        len(enc.encode(af.frame.description or ""))
        for af in aligned
    )

    total_chunks = sum(
        (len(ch.frames) + config.summarizer.chunk_size - 1) // config.summarizer.chunk_size
        for ch in chapters
    )
    n = len(aligned)
    tokens_per_frame = (total_transcript_tokens + total_desc_tokens) / max(n, 1)
    est_map_in = int(tokens_per_frame * config.summarizer.chunk_size * total_chunks)
    est_map_out = int(est_map_in * 0.4)        # extractions ≈ 40% of input
    est_reduce_in = int(est_map_out + total_transcript_tokens * 0.1)
    est_reduce_out = int(est_reduce_in * 0.5)  # summaries ≈ 50% of reduce input
    est_total_in = est_map_in + est_reduce_in
    est_total_out = est_map_out + est_reduce_out
    cost_str = _cost_estimate(config.summarizer.model, est_total_in, est_total_out)

    # Transcription chain label
    configured = config.transcript.providers
    failures = {name for name, _ in (transcript_provider_failures or [])}
    chain_parts = []
    for p in configured:
        if p == transcript_provider_used or (
            transcript_provider_used and transcript_provider_used.lower().startswith(p.replace("_", "").lower()[:6])
        ):
            chain_parts.append(f"{p} ✓")
        elif p in failures or any(name.lower().startswith(p.replace("_", "")[:6].lower()) for name, _ in (transcript_provider_failures or [])):
            chain_parts.append(f"{p} ✗ (failed)")
        else:
            chain_parts.append(f"{p} (not tried)")
    transcription_line = " → ".join(chain_parts) if chain_parts else "none"

    # Embedding dedup gate
    emb_cfg = config.frames.dedup
    if emb_cfg.embedding_similarity:
        if len(aligned) >= emb_cfg.embedding_min_frames:
            emb_line = "yes"
        else:
            emb_line = f"skipped — only {len(aligned)} frames, threshold is {emb_cfg.embedding_min_frames} (lower embedding_min_frames to enable)"
    else:
        emb_line = "disabled in config"

    print("\n=== Preflight Report ===")
    print(f"Video:          {metadata.title}")
    print(f"Duration:       {metadata.duration:.0f}s ({metadata.duration/60:.1f} min)")
    print(f"Frames:         {len(aligned)} (after dedup)")
    print(f"Chapters:       {len(chapters)}")
    print(f"Map chunks:     {total_chunks}")
    print(f"")
    print(f"Transcription:  {transcription_line}")
    print(f"Transcript tok: ~{total_transcript_tokens:,}")
    print(f"")
    # ~1600 tokens/image for Anthropic, ~765 for OpenAI-compat
    img_tokens_per_frame = 1600 if config.summarizer.backend == "anthropic" else 765

    vlm_note = ""
    vlm_cost_str = ""
    if use_vision:
        est_img_in = len(aligned) * img_tokens_per_frame
        est_total_in += est_img_in
        vlm_note = f" (incl. ~{est_img_in:,} image tokens sent directly to LLM)"
    elif config.vlm.enabled:
        # Separate VLM describe step — images go to VLM, not summarizer
        est_vlm_in = len(aligned) * (1600 if config.vlm.backend == "anthropic" else 765)
        est_vlm_out = len(aligned) * 100
        vlm_cost = _cost_estimate(config.vlm.model, est_vlm_in, est_vlm_out)
        vlm_note = f" (VLM describe step skipped in preflight; ~{est_vlm_in:,} img tok separately)"
        if vlm_cost:
            vlm_cost_str = f"\nEst VLM cost:   {vlm_cost}  ({config.vlm.backend} / {config.vlm.model})"

    vision_mode_label = "vision (images → summarizer)" if use_vision else "text (VLM descriptions → summarizer)"
    print(f"LLM:            {config.summarizer.backend} / {config.summarizer.model}")
    print(f"Vision mode:    {vision_mode_label}")
    print(f"Est input tok:  ~{est_total_in:,}  (map: ~{est_map_in:,}  reduce: ~{est_reduce_in:,}){vlm_note}")
    print(f"Est output tok: ~{est_total_out:,}  (map: ~{est_map_out:,}  reduce: ~{est_reduce_out:,})")
    note = "tiktoken cl100k_base; Claude may differ ±15%; excludes VLM image tokens"
    if cost_str:
        print(f"Est LLM cost:   {cost_str}  ({note}){vlm_cost_str}")
    else:
        print(f"Est LLM cost:   unknown model — add pricing to _MODEL_COSTS in pipeline.py")
    print(f"")
    print(f"Emb dedup:      {emb_line}")
    print("========================\n")

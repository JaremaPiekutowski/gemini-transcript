#!/usr/bin/env python3
"""
Transcription pipeline: configure config.py, then run: python main.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from pytubefix import YouTube

import config as app_config
from costs import CostAccumulator, format_cost_summary
import transcribe as tr

CHECKPOINT_VERSION = 1


def pipeline_prompt_fingerprint() -> str:
    payload = (
        repr(app_config.SPEAKERS)
        + "\n"
        + app_config.ADDITIONAL_INFO
        + "\n"
        + app_config.PROMPT_TYPE
        + "\n"
        + app_config.GEMINI_MODEL_TRANSCRIPTION
        + "\n"
        + repr(app_config.TRANSCRIPTION_LANGUAGE_CODES)
        + "\n"
        + app_config.TRANSCRIPTION_MODE
        + "\n"
        + repr(app_config.TRANSCRIPTION_DIARIZATION)
        + "\n"
        + repr(app_config.TRANSCRIPTION_CUSTOM_VOCABULARY)
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def source_identity_fingerprint(identity_reference: str) -> str:
    path = Path(identity_reference)
    if path.is_file():
        stat_result = path.stat()
        key = f"{path.resolve()}:{stat_result.st_size}:{stat_result.st_mtime_ns}"
        return hashlib.sha256(key.encode()).hexdigest()[:32]
    return hashlib.sha256(identity_reference.encode()).hexdigest()[:32]


def folder_inputs_fingerprint(media_paths: list[Path]) -> str:
    parts: list[str] = []
    for path in media_paths:
        stat_result = path.stat()
        parts.append(f"{path.name}:{stat_result.st_size}:{stat_result.st_mtime_ns}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:32]


def pre_diarization_checkpoint_paths(transcript_output_path: str) -> tuple[Path, Path]:
    base = Path(transcript_output_path)
    text_path = base.with_name(f"{base.stem}_pre_diarization{base.suffix}")
    manifest_path = base.with_name(f"{base.stem}_pre_diarization.manifest.json")
    return text_path, manifest_path


def write_pre_diarization_checkpoint(
    transcript_text: str,
    transcript_output_path: str,
    manifest_payload: dict[str, str],
) -> None:
    text_path, manifest_path = pre_diarization_checkpoint_paths(transcript_output_path)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(transcript_text, encoding="utf-8")
    on_disk = {"version": CHECKPOINT_VERSION, **manifest_payload}
    manifest_path.write_text(json.dumps(on_disk, indent=2) + "\n", encoding="utf-8")


def try_load_pre_diarization_checkpoint(
    transcript_output_path: str,
    expected_manifest: dict[str, str],
) -> str | None:
    if not app_config.RESUME_PIPELINE:
        return None
    text_path, manifest_path = pre_diarization_checkpoint_paths(transcript_output_path)
    if not text_path.is_file() or not manifest_path.is_file():
        return None
    try:
        on_disk = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if on_disk.get("version") != CHECKPOINT_VERSION:
        return None
    for key, value in expected_manifest.items():
        if on_disk.get(key) != value:
            return None
    log_line(f"  [resume] Loaded pre-diarization checkpoint from {text_path}")
    return text_path.read_text(encoding="utf-8")


def log_line(message: str) -> None:
    print(message, flush=True)


def download_youtube_audio(url: str, directory: str) -> str:
    os.makedirs(directory, exist_ok=True)
    yt = YouTube(url)
    log_line(f"  Video title: {yt.title}")
    stream = yt.streams.get_audio_only()
    filename = "yt_audio.mp3"
    stream.download(output_path=directory, filename=filename)
    return os.path.join(directory, filename)


def ensure_audio_file(local_path: str) -> tuple[str, str, bool]:
    """
    Returns (path_to_audio, mime_type, needs_delete).
    """
    mime = tr.set_mime_type(local_path)
    if tr.is_video_mime(mime):
        log_line("  [video] Extracting audio with ffmpeg…")
        handle, tmp_path = tempfile.mkstemp(suffix=".mp3")
        os.close(handle)
        try:
            tr.extract_audio_ffmpeg(local_path, tmp_path, log=log_line)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
        return tmp_path, "audio/mpeg", True

    return local_path, mime, False


def resolve_batch_output_directory(transcript_output_path: str) -> Path:
    path = Path(transcript_output_path)
    if path.suffix.lower() == ".txt":
        output_dir = path.parent
    else:
        output_dir = path
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        log_line("Error: set GEMINI_API_KEY in environment or .env")
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    accumulator = CostAccumulator()
    raw_input = app_config.INPUT_PATH.strip()

    log_line("=" * 72)
    log_line("Gemini transcription pipeline")
    log_line("=" * 72)

    temp_files_to_delete: list[str] = []

    log_line("[stage 1/5] Resolving input…")

    try:
        if tr.is_youtube_url(raw_input):
            log_line("  Input type: YouTube URL")
            cache_dir = Path("input/youtube_cache")
            cache_dir.mkdir(parents=True, exist_ok=True)
            audio_path = download_youtube_audio(raw_input, str(cache_dir))
            mime_type = "audio/mpeg"
            speakers = list(app_config.SPEAKERS)
            artifact_base = tr.sanitize_filename(Path(audio_path).stem)
            run_single_audio_pipeline(
                client=client,
                audio_path=audio_path,
                mime_type=mime_type,
                speakers=speakers,
                artifact_base=artifact_base,
                transcript_output_path=app_config.TRANSCRIPT_OUTPUT_PATH,
                notes_output_path=app_config.NOTES_OUTPUT_PATH,
                accumulator=accumulator,
                resume_identity_reference=raw_input,
            )
        else:
            path = Path(raw_input)
            if not path.exists():
                log_line(f"Error: path does not exist: {raw_input}")
                sys.exit(1)

            if path.is_dir():
                log_line(f"  Input type: folder ({path})")
                run_folder_pipeline(
                    client=client,
                    input_folder=path,
                    accumulator=accumulator,
                    temp_files_to_delete=temp_files_to_delete,
                )
            else:
                log_line("  Input type: local file")
                audio_path_maybe_video = str(path.resolve())
                artifact_base = path.stem
                audio_path, mime_type, delete_me = ensure_audio_file(
                    audio_path_maybe_video
                )
                if delete_me:
                    temp_files_to_delete.append(audio_path)
                speakers = list(app_config.SPEAKERS)
                run_single_audio_pipeline(
                    client=client,
                    audio_path=audio_path,
                    mime_type=mime_type,
                    speakers=speakers,
                    artifact_base=artifact_base,
                    transcript_output_path=app_config.TRANSCRIPT_OUTPUT_PATH,
                    notes_output_path=app_config.NOTES_OUTPUT_PATH,
                    accumulator=accumulator,
                    resume_identity_reference=str(path.resolve()),
                )
    finally:
        for path in temp_files_to_delete:
            try:
                os.remove(path)
            except OSError:
                pass

    print_cost_footer(accumulator)


def print_cost_footer(accumulator: CostAccumulator) -> None:
    summary = format_cost_summary(
        accumulator,
        app_config.PRICE_INPUT_USD_PER_MILLION,
        app_config.PRICE_OUTPUT_USD_PER_MILLION,
        app_config.PROMPT_TOKEN_WARN_THRESHOLD,
    )
    log_line("")
    log_line(summary)
    log_line("=" * 72)
    log_line("Done.")
    log_line("=" * 72)


def run_single_audio_pipeline(
    *,
    client: genai.Client,
    audio_path: str,
    mime_type: str,
    speakers: list[str],
    artifact_base: str,
    transcript_output_path: str,
    notes_output_path: str,
    accumulator: CostAccumulator,
    resume_identity_reference: str | None = None,
) -> None:
    prompt = tr.render_transcription_prompt(
        speakers,
        app_config.ADDITIONAL_INFO,
        app_config.PROMPT_TYPE,
    )
    timestamps_mode = app_config.PROMPT_TYPE != "plain"
    chunk_dir = Path("output/chunks")
    chunk_dir.mkdir(parents=True, exist_ok=True)

    identity = resume_identity_reference if resume_identity_reference else audio_path
    pre_diar_manifest = {
        "kind": "single_audio",
        "source_fingerprint": source_identity_fingerprint(identity),
        "prompt_fingerprint": pipeline_prompt_fingerprint(),
    }
    preloaded_transcript = try_load_pre_diarization_checkpoint(
        transcript_output_path,
        pre_diar_manifest,
    )

    if preloaded_transcript is not None:
        log_line("[stage 2/5] Skipping transcription (pre-diarization checkpoint).")
        raw_text = preloaded_transcript
    else:
        log_line("[stage 2/5] Transcribing audio (Gemini)…")
        raw_text = tr.transcribe_audio_file(
            client=client,
            audio_path=audio_path,
            mime_type=mime_type,
            prompt=prompt,
            timestamps_mode=timestamps_mode,
            model=app_config.GEMINI_MODEL_TRANSCRIPTION,
            max_output_tokens=app_config.MAX_OUTPUT_TOKENS_TRANSCRIPTION,
            thinking_budget=app_config.THINKING_BUDGET_TRANSCRIPTION,
            temperature=app_config.TEMPERATURE_TRANSCRIPTION,
            use_chunking=app_config.USE_CHUNKING,
            chunk_duration_minutes=app_config.CHUNK_DURATION_MINUTES,
            overlap_seconds=float(app_config.CHUNK_OVERLAP_SECONDS),
            chunk_artifacts_dir=str(chunk_dir),
            basename_for_artifacts=artifact_base,
            cost_accumulator=accumulator,
            log=log_line,
            resume_from_artifacts=app_config.RESUME_PIPELINE,
            transcription_max_attempts=app_config.TRANSCRIPTION_MAX_ATTEMPTS,
            **tr.transcription_controls_from_config(app_config),
        )
        write_pre_diarization_checkpoint(
            raw_text,
            transcript_output_path,
            pre_diar_manifest,
        )

    if app_config.NORMALIZE_DIARIZATION:
        log_line("[stage 3/5] Normalizing speaker labels (LLM)…")
        normalized = tr.normalize_diarization_with_llm(
            client=client,
            transcript=raw_text,
            speakers=speakers,
            additional_info=app_config.ADDITIONAL_INFO,
            model=app_config.GEMINI_MODEL_DIARIZATION,
            max_output_tokens=app_config.MAX_OUTPUT_TOKENS_DIARIZATION,
            thinking_budget=app_config.THINKING_BUDGET_DIARIZATION,
            temperature=app_config.TEMPERATURE_DIARIZATION,
            cost_accumulator=accumulator,
            log=log_line,
        )
    else:
        log_line("[stage 3/5] Skipping diarization (NORMALIZE_DIARIZATION is False).")
        normalized = raw_text

    if app_config.PROMPT_TYPE == "plain":
        log_line("[stage 4/5] Post-processing plain transcript…")
        final_text = tr.process_transcript(normalized, max_segment_duration=30)
    else:
        final_text = normalized

    out_path = Path(transcript_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_line(f"[stage 4/5] Writing transcript → {out_path}")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(final_text)

    if app_config.MAKE_NOTES:
        notes_path = Path(notes_output_path)
        if (
            app_config.RESUME_PIPELINE
            and notes_path.is_file()
            and notes_path.stat().st_size > 0
            and out_path.is_file()
            and notes_path.stat().st_mtime >= out_path.stat().st_mtime
        ):
            log_line(f"[stage 5/5] Notes up to date (resume) → {notes_path}")
        else:
            log_line("[stage 5/5] Generating meeting notes…")
            from make_notes import generate_note_from_transcript

            note_text = generate_note_from_transcript(
                final_text,
                additional_info=app_config.ADDITIONAL_INFO,
                client=client,
                model=app_config.GEMINI_MODEL_NOTES,
                max_output_tokens=app_config.MAX_OUTPUT_TOKENS_NOTES,
                thinking_budget=app_config.THINKING_BUDGET_NOTES,
                temperature=app_config.TEMPERATURE_NOTES,
                cost_accumulator=accumulator,
                log=log_line,
            )
            notes_path.parent.mkdir(parents=True, exist_ok=True)
            with open(notes_path, "w", encoding="utf-8") as handle:
                handle.write(note_text or "")
            log_line(f"  Notes saved → {notes_path}")
    else:
        log_line("[stage 5/5] Skipping notes (MAKE_NOTES is False).")


def collect_media_files(folder: Path) -> list[Path]:
    allowed = tr.AUDIO_EXTENSIONS | tr.VIDEO_EXTENSIONS
    return tr.natural_sort_paths(
        [path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in allowed]
    )


def run_folder_pipeline(
    *,
    client: genai.Client,
    input_folder: Path,
    accumulator: CostAccumulator,
    temp_files_to_delete: list[str],
) -> None:
    files = collect_media_files(input_folder)
    if not files:
        log_line(f"Error: no audio/video files in {input_folder}")
        sys.exit(1)

    log_line(f"  Found {len(files)} media file(s).")

    if app_config.PARTS:
        pre_diar_manifest = {
            "kind": "merged_parts",
            "input_folder": str(input_folder.resolve()),
            "inputs_fingerprint": folder_inputs_fingerprint(files),
            "prompt_fingerprint": pipeline_prompt_fingerprint(),
        }
        full_transcript = try_load_pre_diarization_checkpoint(
            app_config.TRANSCRIPT_OUTPUT_PATH,
            pre_diar_manifest,
        )

        if full_transcript is not None:
            log_line("[parts] Skipping per-part transcription (pre-diarization checkpoint).")
        else:
            merged_parts: list[str] = []
            for index, file_path in enumerate(files, start=1):
                speakers = app_config.SPEAKERS_MANY_FILES.get(
                    file_path.name,
                    app_config.SPEAKERS,
                )
                log_line("")
                log_line(f"--- Part {index}/{len(files)}: {file_path.name} ---")
                audio_path, mime_type, delete_me = ensure_audio_file(
                    str(file_path.resolve())
                )
                if delete_me:
                    temp_files_to_delete.append(audio_path)

                prompt = tr.render_transcription_prompt(
                    speakers,
                    app_config.ADDITIONAL_INFO,
                    app_config.PROMPT_TYPE,
                )
                timestamps_mode = app_config.PROMPT_TYPE != "plain"
                chunk_dir = Path("output/chunks")
                chunk_dir.mkdir(parents=True, exist_ok=True)

                text = tr.transcribe_audio_file(
                    client=client,
                    audio_path=audio_path,
                    mime_type=mime_type,
                    prompt=prompt,
                    timestamps_mode=timestamps_mode,
                    model=app_config.GEMINI_MODEL_TRANSCRIPTION,
                    max_output_tokens=app_config.MAX_OUTPUT_TOKENS_TRANSCRIPTION,
                    thinking_budget=app_config.THINKING_BUDGET_TRANSCRIPTION,
                    temperature=app_config.TEMPERATURE_TRANSCRIPTION,
                    use_chunking=app_config.USE_CHUNKING,
                    chunk_duration_minutes=app_config.CHUNK_DURATION_MINUTES,
                    overlap_seconds=float(app_config.CHUNK_OVERLAP_SECONDS),
                    chunk_artifacts_dir=str(chunk_dir),
                    basename_for_artifacts=file_path.stem,
                    cost_accumulator=accumulator,
                    log=log_line,
                    resume_from_artifacts=app_config.RESUME_PIPELINE,
                    transcription_max_attempts=app_config.TRANSCRIPTION_MAX_ATTEMPTS,
                    **tr.transcription_controls_from_config(app_config),
                )
                merged_parts.append(
                    f"\n\n### File: {file_path.name}\n\n{text}"
                )

            full_transcript = "\n".join(merged_parts).strip()
            write_pre_diarization_checkpoint(
                full_transcript,
                app_config.TRANSCRIPT_OUTPUT_PATH,
                pre_diar_manifest,
            )

        speaker_union = list(app_config.SPEAKERS)
        log_line("")
        if app_config.NORMALIZE_DIARIZATION:
            log_line("[merge] Normalizing speaker labels on merged transcript…")
            normalized = tr.normalize_diarization_with_llm(
                client=client,
                transcript=full_transcript,
                speakers=speaker_union,
                additional_info=app_config.ADDITIONAL_INFO,
                model=app_config.GEMINI_MODEL_DIARIZATION,
                max_output_tokens=app_config.MAX_OUTPUT_TOKENS_DIARIZATION,
                thinking_budget=app_config.THINKING_BUDGET_DIARIZATION,
                temperature=app_config.TEMPERATURE_DIARIZATION,
                cost_accumulator=accumulator,
                log=log_line,
            )
        else:
            log_line("[merge] Skipping diarization (NORMALIZE_DIARIZATION is False).")
            normalized = full_transcript

        if app_config.PROMPT_TYPE == "plain":
            final_text = tr.process_transcript(normalized, max_segment_duration=30)
        else:
            final_text = normalized

        out_path = Path(app_config.TRANSCRIPT_OUTPUT_PATH)
        if out_path.exists() and out_path.is_dir():
            log_line(f"Error: TRANSCRIPT_OUTPUT_PATH must be a .txt file path, not a directory: {out_path}")
            sys.exit(1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(final_text)
        log_line(f"Merged transcript saved → {out_path}")

        if app_config.MAKE_NOTES:
            notes_path = Path(app_config.NOTES_OUTPUT_PATH)
            if (
                app_config.RESUME_PIPELINE
                and notes_path.is_file()
                and notes_path.stat().st_size > 0
                and out_path.is_file()
                and notes_path.stat().st_mtime >= out_path.stat().st_mtime
            ):
                log_line(f"Notes up to date (resume) → {notes_path}")
            else:
                from make_notes import generate_note_from_transcript

                note_text = generate_note_from_transcript(
                    final_text,
                    additional_info=app_config.ADDITIONAL_INFO,
                    client=client,
                    model=app_config.GEMINI_MODEL_NOTES,
                    max_output_tokens=app_config.MAX_OUTPUT_TOKENS_NOTES,
                    thinking_budget=app_config.THINKING_BUDGET_NOTES,
                    temperature=app_config.TEMPERATURE_NOTES,
                    cost_accumulator=accumulator,
                    log=log_line,
                )
                notes_path.parent.mkdir(parents=True, exist_ok=True)
                with open(notes_path, "w", encoding="utf-8") as handle:
                    handle.write(note_text or "")
                log_line(f"Notes saved → {notes_path}")
        return

    output_dir = resolve_batch_output_directory(app_config.TRANSCRIPT_OUTPUT_PATH)
    log_line(f"  Output directory for per-file transcripts: {output_dir}")

    for file_path in files:
        speakers = app_config.SPEAKERS_MANY_FILES.get(
            file_path.name,
            app_config.SPEAKERS,
        )
        log_line("")
        log_line(f"=== File: {file_path.name} ===")
        artifact_base = file_path.stem
        out_file = output_dir / f"{artifact_base}_transcript.txt"
        audio_path, mime_type, delete_me = ensure_audio_file(
            str(file_path.resolve())
        )
        try:
            run_single_audio_pipeline(
                client=client,
                audio_path=audio_path,
                mime_type=mime_type,
                speakers=speakers,
                artifact_base=artifact_base,
                transcript_output_path=str(out_file),
                notes_output_path=str(output_dir / f"{artifact_base}_notes.txt"),
                accumulator=accumulator,
                resume_identity_reference=str(file_path.resolve()),
            )
        finally:
            if delete_me:
                try:
                    os.remove(audio_path)
                except OSError:
                    pass


if __name__ == "__main__":
    run()

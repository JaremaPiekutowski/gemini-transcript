#!/usr/bin/env python3
"""
Transcription helpers for Gemini: chunking with overlap, file polling, validation.

Entry point for users: python main.py (see config.py).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Callable
from typing import NamedTuple

import httpx
import speech_activity

from jinja2 import Template
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

# After this many consecutive generate_content timeouts, abandon the chunk and continue.
CONSECUTIVE_TIMEOUT_LIMIT = 2
# HTTP / API failures treated like a local request timeout (retry / abandon).
RETRIABLE_SERVER_ERROR_CODES = frozenset({408, 429, 500, 502, 503, 504})
# Diarization and word timestamps are limited to 30 minutes of audio per request.
DEDICATED_TRANSCRIBE_FEATURE_LIMIT_SECONDS = 30 * 60
SPEAKER_TURN_GAP_SECONDS = 1.5
SPEAKER_TURN_MAX_SECONDS = 20.0

# MIME type mapping
MIME_TYPE_MAP = {
    ".m4a": "audio/m4a",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".wma": "audio/x-ms-wma",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
    ".aiff": "audio/aiff",
    ".ape": "audio/x-ape",
    ".amr": "audio/amr",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
    ".flv": "video/x-flv",
    ".wmv": "video/x-ms-wmv",
}

VIDEO_EXTENSIONS = {ext for ext, m in MIME_TYPE_MAP.items() if m.startswith("video/")}
AUDIO_EXTENSIONS = {
    ext
    for ext, m in MIME_TYPE_MAP.items()
    if m.startswith("audio/") or ext == ".webm"
}


class AudioChunk(NamedTuple):
    path: str
    start_offset_seconds: float
    chunk_index: int
    duration_seconds: float


class AudioChunkPlan(NamedTuple):
    """Schedule entry without a temp file path (used for resume without ffmpeg)."""

    chunk_index: int
    start_offset_seconds: float
    duration_seconds: float


def plan_audio_chunk_schedule(
    total_duration_seconds: float,
    chunk_duration_minutes: int,
    overlap_seconds: float,
) -> list[AudioChunkPlan]:
    """Same geometry as split_audio_into_chunks_with_overlap (for resume / planning)."""
    chunk_duration_seconds = chunk_duration_minutes * 60
    step_seconds = max(chunk_duration_seconds - overlap_seconds, 1.0)
    plan: list[AudioChunkPlan] = []
    start_seconds = 0.0
    chunk_index = 0
    while start_seconds < total_duration_seconds:
        duration = min(chunk_duration_seconds, total_duration_seconds - start_seconds)
        plan.append(
            AudioChunkPlan(
                chunk_index=chunk_index,
                start_offset_seconds=start_seconds,
                duration_seconds=duration,
            )
        )
        start_seconds += step_seconds
        chunk_index += 1
        if duration < chunk_duration_seconds:
            break
    return plan


def set_mime_type(input_file: str) -> str:
    _, ext = os.path.splitext(input_file)
    return MIME_TYPE_MAP.get(ext.lower(), "audio/mpeg")


def is_video_mime(mime_type: str) -> bool:
    return mime_type.startswith("video/")


def is_youtube_url(value: str) -> bool:
    value = value.strip().lower()
    return value.startswith("http://") or value.startswith("https://")


def natural_sort_paths(paths: list[Path]) -> list[Path]:
    def natural_sort_key(name: str):
        return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]

    return sorted(paths, key=lambda path: natural_sort_key(path.name))


def timestamp_to_seconds(ts_str: str) -> float | None:
    try:
        ts_str = ts_str.split(".")[0]
        parts = list(map(int, ts_str.split(":")))
        if len(parts) == 3:
            h, m, s = parts
            return float(h * 3600 + m * 60 + s)
        if len(parts) == 2:
            m, s = parts
            return float(m * 60 + s)
    except (ValueError, AttributeError, IndexError):
        return None
    return None


def seconds_to_timestamp(total_seconds: float) -> str:
    if total_seconds is None or total_seconds < 0:
        total_seconds = 0.0
    total_seconds = int(round(total_seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class TranscriptionTimeoutError(RuntimeError):
    pass


class TranscriptionAbandonedAfterTimeouts(RuntimeError):
    """Raised when a chunk hits CONSECUTIVE_TIMEOUT_LIMIT timeouts in a row."""

    pass


def make_could_not_transcribe_placeholder(
    start_offset_seconds: float,
    end_offset_seconds: float,
) -> str:
    start_ts = seconds_to_timestamp(int(start_offset_seconds))
    end_ts = seconds_to_timestamp(int(max(end_offset_seconds, start_offset_seconds)))
    return f"[{start_ts} - {end_ts} COULD NOT BE TRANSCRIBED]"


def is_retriable_server_error(exc: BaseException) -> bool:
    if not isinstance(exc, genai_errors.ServerError):
        return False
    return getattr(exc, "code", None) in RETRIABLE_SERVER_ERROR_CODES


def run_ffmpeg(command: list[str], *, error_label: str = "ffmpeg") -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        tail = (result.stderr or "")[-2000:]
        raise RuntimeError(f"{error_label} failed: {tail}")
    return result


def get_audio_duration(audio_file_path: str) -> float:
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", audio_file_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")
    try:
        info = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe JSON parse error: {exc}") from exc

    if "format" in info and "duration" in info["format"]:
        return float(info["format"]["duration"])

    cmd_streams = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-select_streams",
        "a:0",
        audio_file_path,
    ]
    result_streams = subprocess.run(cmd_streams, capture_output=True, text=True)
    if result_streams.returncode == 0:
        try:
            info_streams = json.loads(result_streams.stdout)
            if info_streams.get("streams"):
                stream = info_streams["streams"][0]
                if "duration" in stream:
                    return float(stream["duration"])
        except (json.JSONDecodeError, KeyError, ValueError):
            pass

    raise RuntimeError(f"Could not determine duration for {audio_file_path}")


def extract_audio_ffmpeg(
    video_path: str,
    output_audio_path: str,
    log: Callable[[str], None] = print,
) -> None:
    os.makedirs(os.path.dirname(output_audio_path) or ".", exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "libmp3lame",
        "-q:a",
        "2",
        output_audio_path,
    ]
    log(f"  Running: ffmpeg extract audio → {output_audio_path}")
    run_ffmpeg(cmd, error_label="ffmpeg extract audio")


def schedule_entries_to_plans(
    entries: list[speech_activity.ChunkScheduleEntry],
) -> list[AudioChunkPlan]:
    return [
        AudioChunkPlan(
            chunk_index=entry.chunk_index,
            start_offset_seconds=entry.start_offset_seconds,
            duration_seconds=entry.duration_seconds,
        )
        for entry in entries
    ]


def build_chunk_schedule(
    audio_file_path: str,
    total_duration_seconds: float,
    *,
    chunk_duration_minutes: int,
    overlap_seconds: float,
    use_speech_aware_chunking: bool,
    silence_noise_db: float,
    silence_min_duration_seconds: float,
    log: Callable[[str], None] = print,
) -> list[AudioChunkPlan]:
    if not use_speech_aware_chunking:
        return plan_audio_chunk_schedule(
            total_duration_seconds,
            chunk_duration_minutes,
            overlap_seconds,
        )

    speech_regions = speech_activity.detect_speech_regions(
        audio_file_path,
        noise_db=silence_noise_db,
        min_silence_duration_seconds=silence_min_duration_seconds,
    )
    schedule = schedule_entries_to_plans(
        speech_activity.plan_speech_aware_chunk_schedule(
            total_duration_seconds,
            speech_regions,
            chunk_duration_minutes,
            overlap_seconds,
        )
    )
    log(
        f"  Speech-aware chunking: {len(speech_regions)} speech region(s) → "
        f"{len(schedule)} chunk(s)."
    )
    return schedule


def split_audio_into_chunks_with_overlap(
    audio_file_path: str,
    schedule: list[AudioChunkPlan],
    log: Callable[[str], None] = print,
) -> list[AudioChunk]:
    temp_dir = tempfile.mkdtemp(prefix="audio_chunks_")
    file_extension = os.path.splitext(audio_file_path)[1] or ".mp3"
    chunks: list[AudioChunk] = []

    for entry in schedule:
        start_seconds = entry.start_offset_seconds
        duration = entry.duration_seconds
        chunk_index = entry.chunk_index
        chunk_file_path = os.path.join(temp_dir, f"chunk_{chunk_index:03d}{file_extension}")

        cmd = [
            "ffmpeg",
            "-ss",
            str(start_seconds),
            "-i",
            audio_file_path,
            "-t",
            str(duration),
            "-c",
            "copy",
            "-y",
            chunk_file_path,
        ]
        try:
            run_ffmpeg(cmd, error_label=f"ffmpeg chunk {chunk_index}")
        except RuntimeError:
            log("  Copy mode failed for chunk; re-encoding with libmp3lame…")
            if not chunk_file_path.endswith(".mp3"):
                chunk_file_path = os.path.join(temp_dir, f"chunk_{chunk_index:03d}.mp3")
            cmd_reencode = [
                "ffmpeg",
                "-ss",
                str(start_seconds),
                "-i",
                audio_file_path,
                "-t",
                str(duration),
                "-acodec",
                "libmp3lame",
                "-y",
                chunk_file_path,
            ]
            run_ffmpeg(cmd_reencode, error_label=f"ffmpeg chunk {chunk_index} re-encode")

        chunks.append(
            AudioChunk(
                path=chunk_file_path,
                start_offset_seconds=start_seconds,
                chunk_index=chunk_index,
                duration_seconds=duration,
            )
        )

    log(f"  Split into {len(chunks)} chunk(s) in {temp_dir}")
    return chunks


def adjust_transcript_timestamps(transcript_text: str, offset_seconds: float) -> str:
    timestamp_pattern = re.compile(r"\[((?:\d{2}:)?\d{2}:\d{2}(?:\.\d+)?)\]")

    def adjust_timestamp(match: re.Match[str]) -> str:
        ts_str = match.group(1)
        original_seconds = timestamp_to_seconds(ts_str)
        if original_seconds is None:
            return match.group(0)
        adjusted_seconds = original_seconds + offset_seconds
        adjusted_ts = seconds_to_timestamp(adjusted_seconds)
        return f"[{adjusted_ts}]"

    return timestamp_pattern.sub(adjust_timestamp, transcript_text)


_LINE_WITH_TIMESTAMP = re.compile(r"^\[((?:\d{2}:)?\d{2}:\d{2}(?:\.\d+)?)\]")


def strip_chunk_overlap_lines(
    transcript_text: str,
    chunk_index: int,
    chunk_start_offset_seconds: float,
    overlap_seconds: float,
    use_timestamps: bool,
) -> str:
    if chunk_index == 0 or not use_timestamps:
        return transcript_text
    cutoff_abs = chunk_start_offset_seconds + overlap_seconds
    kept: list[str] = []
    for line in transcript_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _LINE_WITH_TIMESTAMP.match(stripped)
        if match:
            sec = timestamp_to_seconds(match.group(1))
            if sec is not None and sec < cutoff_abs:
                continue
        kept.append(stripped)
    return "\n".join(kept)


def cleanup_chunks(chunk_list: list[AudioChunk]) -> None:
    if not chunk_list:
        return
    temp_dir = os.path.dirname(chunk_list[0].path)
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)


def wait_for_file_active(
    client: genai.Client,
    uploaded_file,
    log: Callable[[str], None] = print,
) -> None:
    name = uploaded_file.name
    current = uploaded_file
    log(
        f"  Files API: upload state is {current.state.name} "
        f"(polling only if still PROCESSING, otherwise continues immediately)…"
    )
    poll_index = 0
    while current.state == types.FileState.PROCESSING:
        if poll_index == 0:
            log("  Waiting for uploaded file preprocessing (PROCESSING → ACTIVE)…")
        elif poll_index % 5 == 0:
            log(f"  Still preprocessing file… ({current.state.name}, ~{poll_index * 5}s)")
        time.sleep(5)
        current = client.files.get(name=name)
        poll_index += 1

    if current.state == types.FileState.FAILED:
        raise RuntimeError(f"File processing failed for {name}")

    log(f"  File ready ({current.state.name}).")


def finish_reason_name(candidate) -> str:
    fr = getattr(candidate, "finish_reason", None)
    if fr is None:
        return "UNKNOWN"
    return getattr(fr, "name", str(fr))


def extract_generate_content_text(response) -> str:
    """
    Prefer response.text; fall back to joining non-thought text parts (Flash / thinking quirks).
    """
    if response is None:
        return ""
    blob = getattr(response, "text", None)
    if blob is not None and str(blob).strip():
        return str(blob)
    pieces: list[str] = []
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        if content is None:
            continue
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "thought", None):
                continue
            fragment = getattr(part, "text", None)
            if fragment:
                pieces.append(fragment)
    return "\n".join(pieces)


def log_generate_content_diagnostics(
    response,
    label: str,
    log: Callable[[str], None],
) -> None:
    prompt_feedback = getattr(response, "prompt_feedback", None)
    if prompt_feedback is not None:
        log(f"  ⚠️  {label} prompt_feedback={prompt_feedback!r}")
    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        log(
            f"  ⚠️  {label} usage_metadata: prompt={getattr(usage, 'prompt_token_count', None)!r} "
            f"candidates={getattr(usage, 'candidates_token_count', None)!r} "
            f"thoughts={getattr(usage, 'thoughts_token_count', None)!r}"
        )
    candidates = getattr(response, "candidates", None) or []
    log(f"  ⚠️  {label} candidate count={len(candidates)}")
    for index, candidate in enumerate(candidates):
        log(
            f"  ⚠️  {label} candidate[{index}] finish_reason={finish_reason_name(candidate)} "
            f"safety_ratings={getattr(candidate, 'safety_ratings', None)!r}"
        )
        content = getattr(candidate, "content", None)
        if content is None:
            log(f"  ⚠️  {label} candidate[{index}]: content is None")
            continue
        parts = getattr(content, "parts", None) or []
        log(f"  ⚠️  {label} candidate[{index}]: {len(parts)} part(s)")
        for part_index, part in enumerate(parts):
            log(
                f"  ⚠️  {label} part[{part_index}]: thought={getattr(part, 'thought', None)!r} "
                f"text_chars={len(getattr(part, 'text', None) or '')}"
            )


def is_silence_only_transcript(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", text.strip().lower())
    return normalized in {"[silence]", "[silence / no speech]"}


def make_silence_placeholder(
    *,
    timestamps_mode: bool,
    start_offset_seconds: float,
) -> str:
    if timestamps_mode:
        relative_seconds = max(int(start_offset_seconds) + 1, 1)
        timestamp = seconds_to_timestamp(relative_seconds)
        return f"[{timestamp}] [SILENCE / NO SPEECH]"
    return "[SILENCE / NO SPEECH]"


def is_malformed_empty_response(response) -> bool:
    if not response.candidates:
        return True
    candidate = response.candidates[0]
    reason_name = finish_reason_name(candidate)
    text = extract_generate_content_text(response)
    if text.strip():
        return False
    return reason_name in {"MALFORMED_RESPONSE", "UNKNOWN"} or not text.strip()


def validate_transcription_response(
    response,
    chunk_label: str,
    chunk_duration_seconds: float | None,
    log: Callable[[str], None],
    check_short_length: bool = True,
) -> str:
    if not response.candidates:
        log_generate_content_diagnostics(response, chunk_label, log)
        raise RuntimeError(f"{chunk_label}: no candidates in response")
    candidate = response.candidates[0]
    reason_name = finish_reason_name(candidate)
    if reason_name != "STOP":
        log(f"  ⚠️  {chunk_label}: unusual finish_reason={reason_name}")

    text = extract_generate_content_text(response)
    if not text or not str(text).strip():
        log_generate_content_diagnostics(response, chunk_label, log)
        raise RuntimeError(f"{chunk_label}: empty response text, finish_reason={reason_name}")

    if is_silence_only_transcript(text):
        return text.strip()

    if not check_short_length or chunk_duration_seconds is None:
        return text

    expected_min_chars = max(int(chunk_duration_seconds * 0.3), 50)
    if len(text) < expected_min_chars:
        log(
            f"  ⚠️  {chunk_label}: short transcript ({len(text)} chars) for "
            f"~{chunk_duration_seconds:.0f}s audio — check quality or model limits."
        )
    return text


def _config_with_request_timeout(
    config: types.GenerateContentConfig | None,
    timeout_seconds: float,
) -> types.GenerateContentConfig:
    """Attach a real httpx timeout (ms) so the socket is aborted, not only abandoned."""
    http_options = types.HttpOptions(
        timeout=max(1, int(timeout_seconds * 1000)),
        # Do not let the SDK silently multiply wait time on hung requests.
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    if config is None:
        return types.GenerateContentConfig(http_options=http_options)
    return config.model_copy(update={"http_options": http_options})


def generate_with_usage(
    *,
    client: genai.Client,
    model: str,
    contents,
    config: types.GenerateContentConfig | None,
    stage: str,
    cost_accumulator,
    log: Callable[[str], None],
    timeout_seconds: float | None = None,
) -> object:
    has_timeout = timeout_seconds is not None and timeout_seconds > 0
    if has_timeout:
        assert timeout_seconds is not None
        log(
            f"  [{stage}] → calling Gemini generate_content on model {model!r} "
            f"(hard timeout {timeout_seconds:.0f}s; progress logged while waiting)…"
        )
        call_config = _config_with_request_timeout(config, timeout_seconds)
    else:
        log(
            f"  [{stage}] → calling Gemini generate_content on model {model!r} "
            f"(no timeout configured)…"
        )
        call_config = config

    t0 = time.perf_counter()

    def call_generate_content() -> object:
        return client.models.generate_content(
            model=model,
            contents=contents,
            config=call_config,
        )

    if has_timeout:
        assert timeout_seconds is not None
        # Safety net slightly above httpx timeout so the transport can abort first.
        watchdog_seconds = timeout_seconds + 5.0
        heartbeat_seconds = min(15.0, max(5.0, timeout_seconds / 6.0))
        # Do NOT use `with ThreadPoolExecutor`: on timeout its __exit__ calls
        # shutdown(wait=True) and blocks until the hung HTTP call finishes.
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            future = executor.submit(call_generate_content)
            deadline = time.monotonic() + watchdog_seconds
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TranscriptionTimeoutError(
                        f"{stage}: generate_content timed out after {timeout_seconds:.0f}s"
                    )
                try:
                    response = future.result(timeout=min(heartbeat_seconds, remaining))
                    break
                except FuturesTimeoutError:
                    elapsed = time.perf_counter() - t0
                    log(
                        f"  [{stage}] still waiting… {elapsed:.0f}s "
                        f"(limit {timeout_seconds:.0f}s)"
                    )
                except httpx.TimeoutException as exc:
                    raise TranscriptionTimeoutError(
                        f"{stage}: generate_content timed out after {timeout_seconds:.0f}s"
                    ) from exc
                except genai_errors.ServerError as exc:
                    if is_retriable_server_error(exc):
                        raise TranscriptionTimeoutError(
                            f"{stage}: generate_content failed with HTTP {exc.code} "
                            f"({getattr(exc, 'status', None) or 'server error'}) "
                            f"after ~{timeout_seconds:.0f}s"
                        ) from exc
                    raise
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    else:
        try:
            response = call_generate_content()
        except httpx.TimeoutException as exc:
            raise TranscriptionTimeoutError(
                f"{stage}: generate_content timed out (HTTP client timeout)"
            ) from exc
        except genai_errors.ServerError as exc:
            if is_retriable_server_error(exc):
                raise TranscriptionTimeoutError(
                    f"{stage}: generate_content failed with HTTP {exc.code} "
                    f"({getattr(exc, 'status', None) or 'server error'})"
                ) from exc
            raise

    elapsed = time.perf_counter() - t0
    if cost_accumulator is not None:
        cost_accumulator.add_from_response(stage, response)
    log(f"  [{stage}] generate_content returned OK in {elapsed:.1f}s")
    if response.usage_metadata:
        md = response.usage_metadata
        log(
            f"  [{stage}] usage: prompt={md.prompt_token_count or 0} "
            f"candidates={md.candidates_token_count or 0}"
        )
    return response


# --- Prompt templates ---
prompt_template_timestamps_content = """Generate a transcript of the audio with timestamps and speaker identification.

Format each line like:
[00:00:00] Name: spoken text.

Context about the recording (roles, project, setting):
{{ additional_info | trim }}

CRITICAL:
1) Do not repeat the same fragment. If you can't understand the fragment, add [indistinct] and continue.
2) Speakers in this recording are EXCLUSIVELY these people:
{% if speakers %}
{% for speaker in speakers %}
- {{ speaker }}
{% endfor %}
{% else %}
(Names unknown — use "Unknown" only when necessary.)
{% endif %}

Use ONLY the names listed above for known speakers. Do NOT use labels like "Speaker A" or "Speaker B".
If you genuinely cannot map a voice to one of the listed names, use exactly: Unknown

If there is music or a short jingle:
[00:01:02] [MUSIC]

If you can name the music or jingle, use that instead of [MUSIC].

Other identifiable sounds: e.g. [00:01:02] [Bell ringing]

Keep each caption short (a few sentences). Signify the end with [END] if applicable.

If there is no intelligible speech (only silence, hum, rustle, or distant noise), return exactly one line:
[SILENCE]
Do not invent dialogue for silent segments.

No markdown (no **bold**, no bullets). Transcribe in the language spoken.

Spell names of people, products, and titles correctly using audio context."""

prompt_template_plain_content = """Generate a plain transcript of the audio. Identify speakers by name.

Recording context:
{{ additional_info | trim }}

Known speakers (use only these names for identified voices):
{% if speakers %}
{% for speaker in speakers %}
- {{ speaker }}
{% endfor %}
{% endif %}

Do not use markdown. Transcribe in the language of the audio. Spell proper nouns correctly.

If there is no intelligible speech (only silence, hum, rustle, or distant noise), return exactly:
[SILENCE]
Do not invent dialogue for silent segments."""

prompt_template_timestamps = Template(prompt_template_timestamps_content)
prompt_template_plain = Template(prompt_template_plain_content)


def render_transcription_prompt(
    speakers: list[str] | None,
    additional_info: str,
    prompt_type: str,
) -> str:
    extra = additional_info or ""
    if prompt_type == "plain":
        return prompt_template_plain.render(speakers=speakers or [], additional_info=extra)
    return prompt_template_timestamps.render(speakers=speakers or [], additional_info=extra)


diarization_prompt_template = Template(
    """You normalize speaker labels in an existing transcript.

Recording context:
{{ additional_info | trim }}

Allowed speaker names (and only these for identified people):
{% for speaker in speakers %}
- {{ speaker }}
{% endfor %}
You may also use exactly: Unknown

Task:
- Rewrite the transcript so every dialogue line uses ONLY names from the list above or "Unknown".
- Fix inconsistent naming across chunks (same person must keep one label throughout).
- Do NOT change facts, or wording intent.
- Re-sequence the timestamps so they continue forward in time.
- Format [HH:MM:SS] Name: text unchanged except for the Name part where needed.

Return ONLY the full normalized transcript text, no preamble."""
)


def effective_thinking_budget(model_name: str, thinking_budget: int) -> int:
    """
    Thinking-only Pro models reject thinking_budget=0.
    Use -1 for automatic budget per Google AI docs.
    """
    if thinking_budget != 0:
        return thinking_budget
    model_lower = model_name.lower()
    if "flash" in model_lower or "lite" in model_lower:
        return thinking_budget
    if "pro" in model_lower:
        return -1
    if "2.5-pro" in model_lower:
        return -1
    return thinking_budget


def resolve_thinking_budget(
    model_name: str,
    thinking_budget: int,
    thinking_budget_cap: int | None,
) -> int:
    budget = effective_thinking_budget(model_name, thinking_budget)
    if thinking_budget_cap is None:
        return budget
    if budget == -1:
        return thinking_budget_cap
    if budget > thinking_budget_cap:
        return thinking_budget_cap
    return budget


def build_transcription_generate_config(
    *,
    model_name: str,
    max_output_tokens: int,
    thinking_budget: int,
    temperature: float,
    thinking_budget_cap: int | None = None,
    log: Callable[[str], None] | None = None,
) -> types.GenerateContentConfig:
    budget = resolve_thinking_budget(model_name, thinking_budget, thinking_budget_cap)
    if budget != thinking_budget and log:
        log(
            f"  Note: model {model_name!r} requires thinking; "
            f"using thinking_budget={budget} instead of {thinking_budget}."
        )
    elif (
        thinking_budget_cap is not None
        and thinking_budget == -1
        and budget == thinking_budget_cap
        and log
    ):
        log(
            f"  Note: capping transcription thinking_budget at {thinking_budget_cap} "
            f"for model {model_name!r}."
        )
    return types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=budget),
        max_output_tokens=max_output_tokens,
        temperature=temperature,
    )


def _artifact_file_nonempty(path: str) -> bool:
    return os.path.isfile(path) and os.path.getsize(path) > 0


def chunk_transcription_params_path(chunk_artifacts_dir: str, basename: str) -> str:
    return os.path.join(chunk_artifacts_dir, f"{basename}_chunk.params.json")


def read_saved_chunk_transcription_params(
    chunk_artifacts_dir: str,
    basename: str,
) -> dict | None:
    path = chunk_transcription_params_path(chunk_artifacts_dir, basename)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def write_chunk_transcription_params(
    chunk_artifacts_dir: str,
    basename: str,
    *,
    chunk_duration_minutes: int,
    overlap_seconds: float,
    use_chunking: bool,
    use_speech_aware_chunking: bool,
    total_duration_seconds: float,
    transcription_model: str,
) -> None:
    os.makedirs(chunk_artifacts_dir, exist_ok=True)
    path = chunk_transcription_params_path(chunk_artifacts_dir, basename)
    payload = {
        "version": 3,
        "chunk_duration_minutes": chunk_duration_minutes,
        "overlap_seconds": overlap_seconds,
        "use_chunking": use_chunking,
        "use_speech_aware_chunking": use_speech_aware_chunking,
        "total_duration_seconds": round(total_duration_seconds, 3),
        "transcription_model": transcription_model,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def saved_chunk_params_match_current(
    saved: dict,
    *,
    chunk_duration_minutes: int,
    overlap_seconds: float,
    use_chunking: bool,
    use_speech_aware_chunking: bool,
    total_duration_seconds: float,
    transcription_model: str,
) -> bool:
    if saved.get("version") != 3:
        return False
    speech_aware_matches = saved.get("use_speech_aware_chunking", False) == use_speech_aware_chunking
    return (
        saved.get("chunk_duration_minutes") == chunk_duration_minutes
        and abs(float(saved.get("overlap_seconds", 0)) - overlap_seconds) < 1e-6
        and saved.get("use_chunking") == use_chunking
        and speech_aware_matches
        and abs(float(saved.get("total_duration_seconds", 0)) - total_duration_seconds) < 0.05
        and saved.get("transcription_model") == transcription_model
    )


def transcription_controls_from_config(config_module) -> dict[str, object]:
    return {
        "skip_mostly_silent_chunks": config_module.SKIP_MOSTLY_SILENT_CHUNKS,
        "mostly_silent_ratio_threshold": config_module.MOSTLY_SILENT_RATIO_THRESHOLD,
        "silence_detect_noise_db": config_module.SILENCE_DETECT_NOISE_DB,
        "silence_detect_min_duration_seconds": config_module.SILENCE_DETECT_MIN_DURATION_SECONDS,
        "use_speech_aware_chunking": config_module.USE_SPEECH_AWARE_CHUNKING,
        "transcription_fallback_model": config_module.GEMINI_MODEL_TRANSCRIPTION_FALLBACK,
        "transcription_fallback_thinking_budget": (
            config_module.THINKING_BUDGET_TRANSCRIPTION_FALLBACK
        ),
        "transcription_request_timeout_seconds": (
            config_module.TRANSCRIPTION_REQUEST_TIMEOUT_SECONDS
        ),
        "malformed_response_max_retries": config_module.MALFORMED_RESPONSE_MAX_RETRIES,
        "transcription_thinking_budget_cap": config_module.TRANSCRIPTION_THINKING_BUDGET_CAP,
        "transcription_language_codes": list(
            getattr(config_module, "TRANSCRIPTION_LANGUAGE_CODES", []) or []
        ),
        "transcription_mode": getattr(config_module, "TRANSCRIPTION_MODE", "verbatim"),
        "transcription_diarization": bool(
            getattr(config_module, "TRANSCRIPTION_DIARIZATION", True)
        ),
        "transcription_custom_vocabulary": list(
            getattr(config_module, "TRANSCRIPTION_CUSTOM_VOCABULARY", []) or []
        ),
    }


def is_dedicated_transcription_model(model_name: str) -> bool:
    return "transcribe" in model_name.lower()


def parse_offset_seconds(value: object) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.endswith("s"):
        text = text[:-1].strip()
    try:
        return float(text)
    except ValueError:
        return None


def append_transcript_token(current: str, token: str) -> str:
    if not current:
        return token
    if token[:1] in ",.;:!?%)]»”":
        return current + token
    if current[-1:] in "([«„":
        return current + token
    return f"{current} {token}"


def iter_interaction_contents(response: object) -> list[object]:
    contents: list[object] = []
    for step in getattr(response, "steps", None) or []:
        step_contents = getattr(step, "content", None)
        if step_contents is None and isinstance(step, dict):
            step_contents = step.get("content")
        if step_contents:
            contents.extend(step_contents)
    outputs = getattr(response, "outputs", None) or []
    contents.extend(outputs)
    return contents


def extract_word_annotations(response: object) -> list[object]:
    words: list[object] = []
    for content in iter_interaction_contents(response):
        annotations = getattr(content, "annotations", None)
        if annotations is None and isinstance(content, dict):
            annotations = content.get("annotations")
        for annotation in annotations or []:
            annotation_type = getattr(annotation, "type", None)
            if annotation_type is None and isinstance(annotation, dict):
                annotation_type = annotation.get("type")
            if annotation_type == "word_info":
                words.append(annotation)
    return words


def annotation_text(annotation: object, field_name: str) -> object:
    if isinstance(annotation, dict):
        return annotation.get(field_name)
    return getattr(annotation, field_name, None)


def extract_interaction_text(response: object) -> str:
    direct = getattr(response, "output_text", None)
    if direct is not None and str(direct).strip():
        return str(direct).strip()
    pieces: list[str] = []
    for content in iter_interaction_contents(response):
        text = content.get("text") if isinstance(content, dict) else getattr(content, "text", None)
        if text and str(text).strip():
            pieces.append(str(text).strip())
    return "\n".join(pieces).strip()


def format_word_annotations(words: list[object], *, timestamps_mode: bool) -> str:
    lines: list[str] = []
    current_speaker: str | None = None
    current_start: float | None = None
    previous_end: float | None = None
    current_text = ""

    def flush() -> None:
        nonlocal current_speaker, current_start, previous_end, current_text
        if current_text.strip():
            speaker = current_speaker or "Unknown"
            if timestamps_mode and current_start is not None:
                timestamp = seconds_to_timestamp(current_start)
                lines.append(f"[{timestamp}] {speaker}: {current_text.strip()}")
            else:
                lines.append(f"{speaker}: {current_text.strip()}")
        current_speaker = None
        current_start = None
        previous_end = None
        current_text = ""

    for word in words:
        token = str(annotation_text(word, "text") or "").strip()
        if not token:
            continue
        speaker_value = annotation_text(word, "speaker")
        speaker = str(speaker_value).strip() if speaker_value else "Unknown"
        start_seconds = parse_offset_seconds(annotation_text(word, "start_offset"))
        end_seconds = parse_offset_seconds(annotation_text(word, "end_offset"))
        gap_seconds = None
        if start_seconds is not None and previous_end is not None:
            gap_seconds = start_seconds - previous_end
        turn_too_long = (
            current_start is not None
            and start_seconds is not None
            and start_seconds - current_start > SPEAKER_TURN_MAX_SECONDS
        )
        speaker_changed = current_speaker is not None and speaker != current_speaker
        long_pause = gap_seconds is not None and gap_seconds >= SPEAKER_TURN_GAP_SECONDS
        if current_text and (speaker_changed or turn_too_long or long_pause):
            flush()
        if not current_text:
            current_speaker = speaker
            current_start = start_seconds
        current_text = append_transcript_token(current_text, token)
        if end_seconds is not None:
            previous_end = end_seconds
        elif start_seconds is not None:
            previous_end = start_seconds

    flush()
    return "\n".join(lines)


def format_dedicated_transcript(response: object, *, timestamps_mode: bool) -> str:
    words = extract_word_annotations(response)
    if words:
        formatted = format_word_annotations(words, timestamps_mode=timestamps_mode)
        if formatted.strip():
            return formatted.strip()
    return extract_interaction_text(response).strip()


def build_transcription_interaction_config(
    *,
    language_codes: list[str],
    transcription_mode: str,
    diarization: bool,
    word_timestamps: bool,
    custom_vocabulary: list[str],
    log: Callable[[str], None],
) -> dict[str, object] | None:
    """Return generation_config for gemini-3.5-transcribe, or None for API defaults."""
    mode_name = (transcription_mode or "verbatim").strip().lower()
    if mode_name not in {"verbatim", "smart"}:
        log(f"  Unknown TRANSCRIPTION_MODE {transcription_mode!r}; using verbatim.")
        mode_name = "verbatim"

    transcription_config: dict[str, object] = {}
    if language_codes:
        transcription_config["language_codes"] = list(language_codes)

    wants_verbatim_features = diarization or word_timestamps
    if mode_name == "smart" and wants_verbatim_features:
        log(
            "  Smart transcription cannot use speaker diarization or word timestamps; "
            "sending mode=smart only."
        )
        transcription_config["mode"] = "smart"
        if custom_vocabulary:
            transcription_config["custom_vocabulary"] = list(custom_vocabulary)
        return {"transcription_config": transcription_config}

    if mode_name == "smart":
        transcription_config["mode"] = "smart"
        if custom_vocabulary:
            transcription_config["custom_vocabulary"] = list(custom_vocabulary)
        return {"transcription_config": transcription_config} if transcription_config else None

    if custom_vocabulary and wants_verbatim_features:
        log(
            "  Custom vocabulary is skipped: it cannot be combined with "
            "speaker diarization or word timestamps."
        )
        custom_vocabulary = []

    verbatim_mode: dict[str, object] = {"type": "verbatim"}
    if diarization:
        verbatim_mode["diarization_mode"] = "speaker"
    if word_timestamps:
        verbatim_mode["timestamp_granularities"] = ["word"]
    if len(verbatim_mode) > 1:
        transcription_config["mode"] = verbatim_mode
    if custom_vocabulary:
        transcription_config["custom_vocabulary"] = list(custom_vocabulary)
    if not transcription_config:
        return None
    return {"transcription_config": transcription_config}


def is_retriable_interaction_error(exc: BaseException) -> bool:
    if type(exc).__name__ in {
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
        "APIConnectionError",
    }:
        return True
    status_code = getattr(exc, "status_code", None)
    return status_code in RETRIABLE_SERVER_ERROR_CODES


def request_transcription_interaction(
    *,
    client: genai.Client,
    model_name: str,
    uploaded,
    generation_config: dict[str, object] | None,
    stage: str,
    cost_accumulator,
    log: Callable[[str], None],
    timeout_seconds: float | None,
) -> object:
    file_uri = getattr(uploaded, "uri", None)
    if not file_uri:
        raise RuntimeError(f"{stage}: uploaded audio has no Files API uri")
    file_mime_type = getattr(uploaded, "mime_type", None) or "audio/mpeg"
    request_kwargs: dict[str, object] = {
        "model": model_name,
        "input": [
            {
                "type": "audio",
                "uri": file_uri,
                "mime_type": file_mime_type,
            }
        ],
    }
    if generation_config is not None:
        request_kwargs["generation_config"] = generation_config

    has_timeout = timeout_seconds is not None and timeout_seconds > 0
    if has_timeout:
        assert timeout_seconds is not None
        request_kwargs["timeout"] = timeout_seconds
        log(
            f"  [{stage}] → calling Gemini interactions.create on model {model_name!r} "
            f"(hard timeout {timeout_seconds:.0f}s; progress logged while waiting)…"
        )
    else:
        log(
            f"  [{stage}] → calling Gemini interactions.create on model {model_name!r} "
            f"(no timeout configured)…"
        )

    t0 = time.perf_counter()

    def call_create() -> object:
        return client.interactions.create(**request_kwargs)

    if has_timeout:
        assert timeout_seconds is not None
        watchdog_seconds = timeout_seconds + 5.0
        heartbeat_seconds = min(15.0, max(5.0, timeout_seconds / 6.0))
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            future = executor.submit(call_create)
            deadline = time.monotonic() + watchdog_seconds
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TranscriptionTimeoutError(
                        f"{stage}: interactions.create timed out after {timeout_seconds:.0f}s"
                    )
                try:
                    response = future.result(timeout=min(heartbeat_seconds, remaining))
                    break
                except FuturesTimeoutError:
                    elapsed = time.perf_counter() - t0
                    log(
                        f"  [{stage}] still waiting… {elapsed:.0f}s "
                        f"(limit {timeout_seconds:.0f}s)"
                    )
                except httpx.TimeoutException as exc:
                    raise TranscriptionTimeoutError(
                        f"{stage}: interactions.create timed out after {timeout_seconds:.0f}s"
                    ) from exc
                except Exception as exc:
                    if is_retriable_interaction_error(exc):
                        raise TranscriptionTimeoutError(
                            f"{stage}: interactions.create failed ({type(exc).__name__}) "
                            f"after ~{timeout_seconds:.0f}s"
                        ) from exc
                    raise
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    else:
        try:
            response = call_create()
        except httpx.TimeoutException as exc:
            raise TranscriptionTimeoutError(
                f"{stage}: interactions.create timed out (HTTP client timeout)"
            ) from exc
        except Exception as exc:
            if is_retriable_interaction_error(exc):
                raise TranscriptionTimeoutError(
                    f"{stage}: interactions.create failed ({type(exc).__name__})"
                ) from exc
            raise

    if has_timeout:
        assert timeout_seconds is not None
        response = wait_until_interaction_settled(
            client,
            response,
            timeout_seconds=timeout_seconds,
            started_at=t0,
            stage=stage,
            log=log,
        )

    elapsed = time.perf_counter() - t0
    if cost_accumulator is not None:
        cost_accumulator.add_from_response(stage, response)
    log(f"  [{stage}] interactions.create returned {getattr(response, 'status', None)!r} in {elapsed:.1f}s")
    usage = getattr(response, "usage", None)
    if usage is not None:
        log(
            f"  [{stage}] usage: input={getattr(usage, 'total_input_tokens', 0) or 0} "
            f"output={getattr(usage, 'total_output_tokens', 0) or 0}"
        )
    return response


def wait_until_interaction_settled(
    client: genai.Client,
    response: object,
    *,
    timeout_seconds: float,
    started_at: float,
    stage: str,
    log: Callable[[str], None],
) -> object:
    deadline = started_at + timeout_seconds
    current = response
    while getattr(current, "status", None) in {"in_progress", "requires_action"}:
        if time.perf_counter() >= deadline:
            raise TranscriptionTimeoutError(
                f"{stage}: interaction still {getattr(current, 'status', None)!r} "
                f"after {timeout_seconds:.0f}s"
            )
        elapsed = time.perf_counter() - started_at
        log(f"  [{stage}] interaction status={getattr(current, 'status', None)!r} after {elapsed:.0f}s")
        time.sleep(5)
        interaction_id = getattr(current, "id", None)
        if not interaction_id:
            break
        current = client.interactions.get(interaction_id)
    return current


def acceptable_transcript_text(
    text: str,
    *,
    chunk_label: str,
    chunk_duration_seconds: float | None,
    log: Callable[[str], None],
) -> str:
    if is_silence_only_transcript(text):
        return text.strip()
    if chunk_duration_seconds is None:
        return text
    expected_min_chars = max(int(chunk_duration_seconds * 0.3), 50)
    if len(text) < expected_min_chars:
        log(
            f"  ⚠️  {chunk_label}: short transcript ({len(text)} chars) for "
            f"~{chunk_duration_seconds:.0f}s audio — check quality or model limits."
        )
    return text


def transcribe_uploaded_audio(
    *,
    client: genai.Client,
    uploaded,
    prompt: str,
    primary_model: str,
    primary_gen_config: types.GenerateContentConfig | None,
    fallback_model: str | None,
    fallback_gen_config: types.GenerateContentConfig | None,
    stage_prefix: str,
    chunk_label: str,
    chunk_duration_seconds: float | None,
    cost_accumulator,
    log: Callable[[str], None],
    transcription_max_attempts: int,
    malformed_response_max_retries: int,
    request_timeout_seconds: float | None,
    timestamps_mode: bool = False,
    transcription_language_codes: list[str] | None = None,
    transcription_mode: str = "verbatim",
    transcription_diarization: bool = True,
    transcription_custom_vocabulary: list[str] | None = None,
) -> str | None:
    model_plan: list[tuple[str, types.GenerateContentConfig | None, int]] = [
        (primary_model, primary_gen_config, max(1, transcription_max_attempts)),
    ]
    if fallback_model and fallback_model != primary_model:
        if is_dedicated_transcription_model(fallback_model) or fallback_gen_config is not None:
            model_plan.append((fallback_model, fallback_gen_config, 1))

    language_codes = list(transcription_language_codes or [])
    custom_vocabulary = list(transcription_custom_vocabulary or [])
    word_timestamps = timestamps_mode and transcription_mode.strip().lower() != "smart"
    interaction_config = build_transcription_interaction_config(
        language_codes=language_codes,
        transcription_mode=transcription_mode,
        diarization=transcription_diarization,
        word_timestamps=word_timestamps,
        custom_vocabulary=custom_vocabulary,
        log=log,
    )

    consecutive_timeouts = 0
    for model_index, (model_name, generation_config, max_attempts) in enumerate(model_plan):
        if model_index > 0:
            log(f"  {chunk_label}: trying fallback transcription model {model_name!r}…")
        malformed_failures = 0
        for attempt_index in range(max_attempts):
            if attempt_index > 0:
                log(
                    f"  {chunk_label}: retry {attempt_index + 1}/{max_attempts} "
                    f"on {model_name!r} (no usable text from model)…"
                )
                time.sleep(min(8.0, 2.0 * attempt_index))

            stage_name = stage_prefix if attempt_index == 0 else f"{stage_prefix}_retry_{attempt_index}"
            try:
                if is_dedicated_transcription_model(model_name):
                    response = request_transcription_interaction(
                        client=client,
                        model_name=model_name,
                        uploaded=uploaded,
                        generation_config=interaction_config,
                        stage=stage_name,
                        cost_accumulator=cost_accumulator,
                        log=log,
                        timeout_seconds=request_timeout_seconds,
                    )
                else:
                    if generation_config is None:
                        log(f"  ⚠️  {chunk_label}: no generate_content config for {model_name!r}")
                        break
                    response = generate_with_usage(
                        client=client,
                        model=model_name,
                        contents=[prompt, uploaded],
                        config=generation_config,
                        stage=stage_name,
                        cost_accumulator=cost_accumulator,
                        log=log,
                        timeout_seconds=request_timeout_seconds,
                    )
            except TranscriptionTimeoutError as exc:
                consecutive_timeouts += 1
                log(f"  ⚠️  {exc}")
                if consecutive_timeouts >= CONSECUTIVE_TIMEOUT_LIMIT:
                    log(
                        f"  ⚠️  {chunk_label}: {consecutive_timeouts} consecutive timeouts — "
                        f"abandoning chunk and continuing."
                    )
                    raise TranscriptionAbandonedAfterTimeouts(
                        f"{chunk_label}: abandoned after {consecutive_timeouts} consecutive timeouts"
                    ) from exc
                continue

            consecutive_timeouts = 0
            if is_dedicated_transcription_model(model_name):
                status = getattr(response, "status", None)
                text = format_dedicated_transcript(response, timestamps_mode=timestamps_mode)
                if status in {"failed", "cancelled"} or not text:
                    log(
                        f"  ⚠️  {chunk_label}: interactions status={status!r}, "
                        f"text_chars={len(text)} from {model_name!r} "
                        f"(attempt {attempt_index + 1}/{max_attempts})."
                    )
                    continue
                if status == "incomplete":
                    expected_min_chars = 50
                    if chunk_duration_seconds is not None:
                        expected_min_chars = max(int(chunk_duration_seconds * 0.3), 50)
                    if len(text) < expected_min_chars:
                        log(
                            f"  ⚠️  {chunk_label}: incomplete transcript ({len(text)} chars) "
                            f"from {model_name!r}."
                        )
                        continue
                    log(f"  ⚠️  {chunk_label}: interaction status=incomplete; keeping returned text.")
                if timestamps_mode and not extract_word_annotations(response):
                    log(
                        f"  ⚠️  {chunk_label}: no word timestamps in the response; "
                        "chunk overlap will not be trimmed."
                    )
                return acceptable_transcript_text(
                    text,
                    chunk_label=chunk_label,
                    chunk_duration_seconds=chunk_duration_seconds,
                    log=log,
                )

            try:
                return validate_transcription_response(
                    response,
                    chunk_label,
                    chunk_duration_seconds,
                    log,
                )
            except RuntimeError:
                if is_malformed_empty_response(response):
                    malformed_failures += 1
                    log(
                        f"  ⚠️  {chunk_label}: empty MALFORMED_RESPONSE from {model_name!r} "
                        f"(attempt {attempt_index + 1}/{max_attempts})."
                    )
                    if malformed_failures > malformed_response_max_retries:
                        break
                elif attempt_index == max_attempts - 1 and model_index == len(model_plan) - 1:
                    log_generate_content_diagnostics(response, chunk_label, log)

    return None


def maybe_skip_silent_chunk(
    *,
    audio_path: str,
    skip_mostly_silent_chunks: bool,
    mostly_silent_ratio_threshold: float,
    silence_detect_noise_db: float,
    silence_detect_min_duration_seconds: float,
    timestamps_mode: bool,
    start_offset_seconds: float,
    log: Callable[[str], None],
    chunk_label: str,
) -> str | None:
    if not skip_mostly_silent_chunks:
        return None
    analysis = speech_activity.analyze_audio_silence(
        audio_path,
        noise_db=silence_detect_noise_db,
        min_silence_duration_seconds=silence_detect_min_duration_seconds,
    )
    if not speech_activity.is_mostly_silent(analysis, mostly_silent_ratio_threshold):
        return None
    log(
        f"  {chunk_label}: mostly silent ({analysis.silent_ratio:.0%} silence); "
        f"skipping Gemini transcription."
    )
    return make_silence_placeholder(
        timestamps_mode=timestamps_mode,
        start_offset_seconds=start_offset_seconds,
    )


def full_transcription_artifact_path(chunk_artifacts_dir: str, basename: str) -> str:
    return os.path.join(chunk_artifacts_dir, f"{basename}_full.txt")


def stitch_from_chunk_artifacts(
    schedule: list[AudioChunkPlan],
    chunk_artifacts_dir: str,
    basename_for_artifacts: str,
    timestamps_mode: bool,
    overlap_seconds: float,
) -> str:
    all_parts: list[str] = []
    for entry in schedule:
        artifact_path = os.path.join(
            chunk_artifacts_dir,
            f"{basename_for_artifacts}_chunk_{entry.chunk_index + 1}.txt",
        )
        piece = Path(artifact_path).read_text(encoding="utf-8")
        if timestamps_mode:
            piece = adjust_transcript_timestamps(piece, entry.start_offset_seconds)
            piece = strip_chunk_overlap_lines(
                piece,
                entry.chunk_index,
                entry.start_offset_seconds,
                overlap_seconds,
                use_timestamps=True,
            )
        all_parts.append(piece)
    return "\n\n".join(all_parts)


def transcribe_audio_file(
    *,
    client: genai.Client,
    audio_path: str,
    mime_type: str,
    prompt: str,
    timestamps_mode: bool,
    model: str,
    max_output_tokens: int,
    thinking_budget: int,
    temperature: float,
    use_chunking: bool,
    chunk_duration_minutes: int,
    overlap_seconds: float,
    chunk_artifacts_dir: str | None,
    basename_for_artifacts: str,
    cost_accumulator,
    log: Callable[[str], None],
    resume_from_artifacts: bool = False,
    transcription_max_attempts: int = 3,
    skip_mostly_silent_chunks: bool = True,
    mostly_silent_ratio_threshold: float = 0.85,
    silence_detect_noise_db: float = -35.0,
    silence_detect_min_duration_seconds: float = 0.5,
    use_speech_aware_chunking: bool = False,
    transcription_fallback_model: str | None = None,
    transcription_fallback_thinking_budget: int = 0,
    transcription_request_timeout_seconds: float | None = 90.0,
    malformed_response_max_retries: int = 0,
    transcription_thinking_budget_cap: int | None = 1024,
    transcription_language_codes: list[str] | None = None,
    transcription_mode: str = "verbatim",
    transcription_diarization: bool = True,
    transcription_custom_vocabulary: list[str] | None = None,
) -> str:
    total_duration = get_audio_duration(audio_path)
    language_codes = list(transcription_language_codes or [])
    custom_vocabulary = list(transcription_custom_vocabulary or [])
    if is_dedicated_transcription_model(model):
        verbatim_features = transcription_mode.strip().lower() != "smart"
        word_timestamps = timestamps_mode and verbatim_features
        diarization_enabled = transcription_diarization and verbatim_features
        features_enabled = diarization_enabled or word_timestamps
        if features_enabled:
            if chunk_duration_minutes * 60 > DEDICATED_TRANSCRIBE_FEATURE_LIMIT_SECONDS:
                log(
                    "  Chunk length exceeds the 30 minute limit for diarization or "
                    "word timestamps; using 25 minute chunks."
                )
                chunk_duration_minutes = 25
            if (not use_chunking) and total_duration > DEDICATED_TRANSCRIBE_FEATURE_LIMIT_SECONDS:
                log(
                    "  File is longer than 30 minutes with diarization or word timestamps; "
                    "turning chunking on."
                )
                use_chunking = True
        log(
            f"  Transcription uses {model} "
            f"(mode={transcription_mode}, diarization={diarization_enabled}, "
            f"word_timestamps={word_timestamps}, languages={language_codes or 'auto'})."
        )
    chunk_seconds = chunk_duration_minutes * 60
    primary_gen_config = None
    if not is_dedicated_transcription_model(model):
        primary_gen_config = build_transcription_generate_config(
            model_name=model,
            max_output_tokens=max_output_tokens,
            thinking_budget=thinking_budget,
            temperature=temperature,
            thinking_budget_cap=transcription_thinking_budget_cap,
            log=log,
        )
    fallback_gen_config = None
    if transcription_fallback_model and not is_dedicated_transcription_model(
        transcription_fallback_model
    ):
        fallback_gen_config = build_transcription_generate_config(
            model_name=transcription_fallback_model,
            max_output_tokens=max_output_tokens,
            thinking_budget=transcription_fallback_thinking_budget,
            temperature=temperature,
            thinking_budget_cap=transcription_thinking_budget_cap,
            log=log,
        )

    full_artifact_path: str | None = None
    if chunk_artifacts_dir:
        full_artifact_path = full_transcription_artifact_path(
            chunk_artifacts_dir,
            basename_for_artifacts,
        )

    if not use_chunking or total_duration <= chunk_seconds:
        if (
            resume_from_artifacts
            and full_artifact_path
            and _artifact_file_nonempty(full_artifact_path)
        ):
            log("  Using cached full transcript (single request); skipping API.")
            return Path(full_artifact_path).read_text(encoding="utf-8")

        silent_placeholder = maybe_skip_silent_chunk(
            audio_path=audio_path,
            skip_mostly_silent_chunks=skip_mostly_silent_chunks,
            mostly_silent_ratio_threshold=mostly_silent_ratio_threshold,
            silence_detect_noise_db=silence_detect_noise_db,
            silence_detect_min_duration_seconds=silence_detect_min_duration_seconds,
            timestamps_mode=timestamps_mode,
            start_offset_seconds=0.0,
            log=log,
            chunk_label="transcription_full",
        )
        if silent_placeholder is not None:
            if full_artifact_path:
                os.makedirs(chunk_artifacts_dir or ".", exist_ok=True)
                Path(full_artifact_path).write_text(silent_placeholder, encoding="utf-8")
            return silent_placeholder

        log("  Uploading full audio to Gemini Files API (single request)…")
        uploaded = client.files.upload(file=audio_path, config={"mime_type": mime_type})
        log("  Files upload HTTP request finished.")
        wait_for_file_active(client, uploaded, log=log)
        try:
            text = transcribe_uploaded_audio(
                client=client,
                uploaded=uploaded,
                prompt=prompt,
                primary_model=model,
                primary_gen_config=primary_gen_config,
                fallback_model=transcription_fallback_model,
                fallback_gen_config=fallback_gen_config,
                stage_prefix="transcription_full",
                chunk_label="transcription_full",
                chunk_duration_seconds=total_duration,
                cost_accumulator=cost_accumulator,
                log=log,
                transcription_max_attempts=transcription_max_attempts,
                malformed_response_max_retries=malformed_response_max_retries,
                request_timeout_seconds=transcription_request_timeout_seconds,
                timestamps_mode=timestamps_mode,
                transcription_language_codes=language_codes,
                transcription_mode=transcription_mode,
                transcription_diarization=transcription_diarization,
                transcription_custom_vocabulary=custom_vocabulary,
            )
        except TranscriptionAbandonedAfterTimeouts:
            text = make_could_not_transcribe_placeholder(0.0, total_duration)
            log(
                f"  ⚠️  Full-file transcription abandoned after consecutive timeouts; "
                f"using placeholder: {text}"
            )
        if text is None:
            raise RuntimeError("transcription_full: no usable transcript after all attempts")
        if full_artifact_path:
            os.makedirs(chunk_artifacts_dir or ".", exist_ok=True)
            Path(full_artifact_path).write_text(text, encoding="utf-8")
        return text

    schedule = build_chunk_schedule(
        audio_path,
        total_duration,
        chunk_duration_minutes=chunk_duration_minutes,
        overlap_seconds=overlap_seconds,
        use_speech_aware_chunking=use_speech_aware_chunking,
        silence_noise_db=silence_detect_noise_db,
        silence_min_duration_seconds=silence_detect_min_duration_seconds,
        log=log,
    )
    chunk_count = len(schedule)

    saved_chunk_params: dict | None = None
    if chunk_artifacts_dir:
        saved_chunk_params = read_saved_chunk_transcription_params(
            chunk_artifacts_dir,
            basename_for_artifacts,
        )

    params_match = False
    if saved_chunk_params and saved_chunk_params_match_current(
        saved_chunk_params,
        chunk_duration_minutes=chunk_duration_minutes,
        overlap_seconds=overlap_seconds,
        use_chunking=use_chunking,
        use_speech_aware_chunking=use_speech_aware_chunking,
        total_duration_seconds=total_duration,
        transcription_model=model,
    ):
        params_match = True
    elif saved_chunk_params:
        log(
            "  Chunk checkpoint *_chunk.params.json disagrees with this run "
            "(chunk length, overlap, chunking flags, speech-aware mode, audio duration, or model). "
            "Existing chunk .txt files will not be reused."
        )
    elif resume_from_artifacts:
        log(
            "  No *_chunk.params.json for this track yet — reusing chunk .txt files if present. "
            "Delete output/chunks if you changed chunking settings."
        )
        params_match = True

    def chunk_artifact_path(one_based_index: int) -> str:
        return os.path.join(
            chunk_artifacts_dir or "",
            f"{basename_for_artifacts}_chunk_{one_based_index}.txt",
        )

    all_chunks_on_disk = (
        resume_from_artifacts
        and chunk_artifacts_dir
        and params_match
        and all(
            _artifact_file_nonempty(chunk_artifact_path(index + 1))
            for index in range(chunk_count)
        )
    )

    if all_chunks_on_disk:
        log(
            f"  All {chunk_count} chunk transcripts on disk; stitching without API or ffmpeg."
        )
        return stitch_from_chunk_artifacts(
            schedule,
            chunk_artifacts_dir,
            basename_for_artifacts,
            timestamps_mode,
            overlap_seconds,
        )

    chunking_mode = "speech-aware" if use_speech_aware_chunking else "fixed-time"
    log(
        f"  Chunked transcription ({chunking_mode}): {chunk_duration_minutes} min chunks, "
        f"{overlap_seconds:.0f}s overlap (duration {total_duration:.0f}s)."
    )
    chunks = split_audio_into_chunks_with_overlap(
        audio_path,
        schedule,
        log=log,
    )

    all_parts: list[str] = []
    failed_chunk_indices: list[int] = []
    try:
        for chunk in chunks:
            idx = chunk.chunk_index + 1
            artifact_path = (
                os.path.join(
                    chunk_artifacts_dir,
                    f"{basename_for_artifacts}_chunk_{chunk.chunk_index + 1}.txt",
                )
                if chunk_artifacts_dir
                else None
            )

            use_chunk_cache = (
                resume_from_artifacts
                and artifact_path
                and params_match
                and _artifact_file_nonempty(artifact_path)
            )

            if use_chunk_cache:
                log(
                    f"  [transcription] chunk {idx}/{len(chunks)} "
                    f"(starts {seconds_to_timestamp(int(chunk.start_offset_seconds))}, cached)"
                )
                piece = Path(artifact_path).read_text(encoding="utf-8")
            else:
                log(
                    f"  [transcription] chunk {idx}/{len(chunks)} "
                    f"(starts {seconds_to_timestamp(int(chunk.start_offset_seconds))})"
                )
                chunk_label = f"chunk_{chunk.chunk_index + 1}"
                piece = maybe_skip_silent_chunk(
                    audio_path=chunk.path,
                    skip_mostly_silent_chunks=skip_mostly_silent_chunks,
                    mostly_silent_ratio_threshold=mostly_silent_ratio_threshold,
                    silence_detect_noise_db=silence_detect_noise_db,
                    silence_detect_min_duration_seconds=silence_detect_min_duration_seconds,
                    timestamps_mode=timestamps_mode,
                    start_offset_seconds=chunk.start_offset_seconds,
                    log=log,
                    chunk_label=chunk_label,
                )
                if piece is None:
                    chunk_file_label = os.path.basename(chunk.path)
                    log(f"  Uploading chunk audio file to Gemini Files API ({chunk_file_label})…")
                    uploaded = client.files.upload(file=chunk.path, config={"mime_type": mime_type})
                    log("  Chunk upload HTTP request finished.")
                    wait_for_file_active(client, uploaded, log=log)
                    try:
                        piece = transcribe_uploaded_audio(
                            client=client,
                            uploaded=uploaded,
                            prompt=prompt,
                            primary_model=model,
                            primary_gen_config=primary_gen_config,
                            fallback_model=transcription_fallback_model,
                            fallback_gen_config=fallback_gen_config,
                            stage_prefix=f"transcription_chunk_{chunk.chunk_index + 1}",
                            chunk_label=chunk_label,
                            chunk_duration_seconds=chunk.duration_seconds,
                            cost_accumulator=cost_accumulator,
                            log=log,
                            transcription_max_attempts=transcription_max_attempts,
                            malformed_response_max_retries=malformed_response_max_retries,
                            request_timeout_seconds=transcription_request_timeout_seconds,
                            timestamps_mode=timestamps_mode,
                            transcription_language_codes=language_codes,
                            transcription_mode=transcription_mode,
                            transcription_diarization=transcription_diarization,
                            transcription_custom_vocabulary=custom_vocabulary,
                        )
                    except TranscriptionAbandonedAfterTimeouts:
                        chunk_end_seconds = chunk.start_offset_seconds + chunk.duration_seconds
                        piece = make_could_not_transcribe_placeholder(
                            chunk.start_offset_seconds,
                            chunk_end_seconds,
                        )
                        failed_chunk_indices.append(idx)
                        failed_audio_parent = Path(
                            chunk_artifacts_dir or os.path.join("output", "chunks")
                        )
                        failed_dir = failed_audio_parent / "failed_audio"
                        failed_dir.mkdir(parents=True, exist_ok=True)
                        suffix = Path(chunk.path).suffix or ".mp3"
                        dest_path = failed_dir / (
                            f"{basename_for_artifacts}_chunk_{chunk.chunk_index + 1}{suffix}"
                        )
                        shutil.copy2(chunk.path, dest_path)
                        log(
                            f"  ⚠️  Chunk {idx}/{len(chunks)}: abandoned after consecutive timeouts; "
                            f"placeholder {piece!r}; audio kept at: {dest_path.resolve()}"
                        )

                if piece is None:
                    failed_chunk_indices.append(idx)
                    failed_audio_parent = Path(chunk_artifacts_dir or os.path.join("output", "chunks"))
                    failed_dir = failed_audio_parent / "failed_audio"
                    failed_dir.mkdir(parents=True, exist_ok=True)
                    suffix = Path(chunk.path).suffix or ".mp3"
                    dest_path = failed_dir / (
                        f"{basename_for_artifacts}_chunk_{chunk.chunk_index + 1}{suffix}"
                    )
                    shutil.copy2(chunk.path, dest_path)
                    dest_display = str(dest_path.resolve())
                    chunk_end_seconds = chunk.start_offset_seconds + chunk.duration_seconds
                    log(
                        f"  ⚠️  Chunk {idx}/{len(chunks)}: no usable transcript after all attempts; "
                        f"inserting placeholder and continuing. Audio kept at: {dest_display}"
                    )
                    piece = make_could_not_transcribe_placeholder(
                        chunk.start_offset_seconds,
                        chunk_end_seconds,
                    )

                if chunk_artifacts_dir:
                    os.makedirs(chunk_artifacts_dir, exist_ok=True)
                    with open(artifact_path, "w", encoding="utf-8") as handle:
                        handle.write(piece)

            if timestamps_mode:
                piece = adjust_transcript_timestamps(piece, chunk.start_offset_seconds)
                piece = strip_chunk_overlap_lines(
                    piece,
                    chunk.chunk_index,
                    chunk.start_offset_seconds,
                    overlap_seconds,
                    use_timestamps=True,
                )

            all_parts.append(piece)

    finally:
        cleanup_chunks(chunks)

    if failed_chunk_indices:
        log(
            f"  ⚠️  Transcription finished with {len(failed_chunk_indices)} empty chunk(s): "
            f"{failed_chunk_indices}. Placeholders are in the transcript and in "
            f"{Path(chunk_artifacts_dir or os.path.join('output', 'chunks')) / 'failed_audio'} "
            f"(audio copies for re-try or inspection)."
        )

    if chunk_artifacts_dir:
        write_chunk_transcription_params(
            chunk_artifacts_dir,
            basename_for_artifacts,
            chunk_duration_minutes=chunk_duration_minutes,
            overlap_seconds=overlap_seconds,
            use_chunking=use_chunking,
            use_speech_aware_chunking=use_speech_aware_chunking,
            total_duration_seconds=total_duration,
            transcription_model=model,
        )

    return "\n\n".join(all_parts)


def normalize_diarization_with_llm(
    *,
    client: genai.Client,
    transcript: str,
    speakers: list[str],
    additional_info: str,
    model: str,
    max_output_tokens: int,
    thinking_budget: int,
    temperature: float,
    cost_accumulator,
    log: Callable[[str], None],
) -> str:
    prompt = diarization_prompt_template.render(
        speakers=speakers,
        additional_info=additional_info or "",
    )
    gen_config = build_transcription_generate_config(
        model_name=model,
        max_output_tokens=max_output_tokens,
        thinking_budget=thinking_budget,
        temperature=temperature,
        log=log,
    )
    response = generate_with_usage(
        client=client,
        model=model,
        contents=[prompt, transcript],
        config=gen_config,
        stage="diarization_normalize",
        cost_accumulator=cost_accumulator,
        log=log,
    )
    if not response.candidates:
        log_generate_content_diagnostics(response, "diarization_normalize", log)
        raise RuntimeError("diarization_normalize: no candidates")
    return validate_transcription_response(
        response,
        "diarization_normalize",
        None,
        log,
        check_short_length=False,
    )


def process_transcript(input_text: str, max_segment_duration: int = 30) -> str:
    """Join consecutive lines from same speaker within a time window (optional cleanup)."""
    lines = input_text.strip().splitlines()
    output_lines: list[str] = []
    current_segment_start_ts_str = None
    current_segment_start_seconds = None
    current_speaker = None
    current_text_parts: list[str] = []

    line_regex = re.compile(r"^\[((?:\d{2}:)?\d{2}:\d{2}(?:\.\d+)?)\]\s*([^:]+?):\s*(.*)$")

    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue

        match = line_regex.match(line)

        if not match:
            if current_speaker is not None:
                segment_text = " ".join(filter(None, current_text_parts))
                output_lines.append(
                    f"[{current_segment_start_ts_str}] {current_speaker}: {segment_text}"
                )
                current_speaker = None
                current_text_parts = []
                current_segment_start_ts_str = None
                current_segment_start_seconds = None
            output_lines.append(line)
            continue

        ts_str, speaker, text = match.groups()
        speaker = speaker.strip()
        text = text.strip()
        current_seconds = timestamp_to_seconds(ts_str)

        if current_seconds is None:
            continue

        start_new = False
        if current_speaker is None:
            start_new = True
        elif speaker != current_speaker:
            start_new = True
        elif (
            current_segment_start_seconds is not None
            and current_seconds - current_segment_start_seconds > max_segment_duration
        ):
            start_new = True

        if start_new:
            if current_speaker is not None:
                segment_text = " ".join(filter(None, current_text_parts))
                output_lines.append(
                    f"[{current_segment_start_ts_str}] {current_speaker}: {segment_text}"
                )
            current_segment_start_ts_str = seconds_to_timestamp(current_seconds)
            current_segment_start_seconds = current_seconds
            current_speaker = speaker
            current_text_parts = [text] if text else []
        else:
            if text:
                current_text_parts.append(text)

    if current_speaker is not None:
        segment_text = " ".join(filter(None, current_text_parts))
        output_lines.append(f"[{current_segment_start_ts_str}] {current_speaker}: {segment_text}")

    return "\n".join(output_lines)


def sanitize_filename(filename: str) -> str:
    return "".join(c if c.isalnum() or c in " ._-" else "_" for c in filename)


if __name__ == "__main__":
    print("Use: python main.py   (configuration in config.py)")

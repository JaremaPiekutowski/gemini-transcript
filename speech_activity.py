#!/usr/bin/env python3
"""
Local speech/silence analysis for transcription chunk planning and pre-filtering.
"""

from __future__ import annotations

import re
import subprocess
from typing import NamedTuple


class ChunkScheduleEntry(NamedTuple):
    chunk_index: int
    start_offset_seconds: float
    duration_seconds: float


class SilenceAnalysis(NamedTuple):
    total_duration_seconds: float
    silent_duration_seconds: float
    speech_duration_seconds: float
    silent_ratio: float


_SILENCE_START_PATTERN = re.compile(r"silence_start:\s*([\d.]+)")
_SILENCE_END_PATTERN = re.compile(
    r"silence_end:\s*([\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)"
)


def get_audio_duration_seconds(audio_path: str) -> float:
    from transcribe import get_audio_duration

    return get_audio_duration(audio_path)


def run_ffmpeg_silencedetect(
    audio_path: str,
    *,
    noise_db: float,
    min_silence_duration_seconds: float,
) -> str:
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        audio_path,
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_silence_duration_seconds}",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg silencedetect failed: {result.stderr[-2000:]}")
    return result.stderr


def parse_silence_periods(stderr_text: str) -> list[tuple[float, float]]:
    periods: list[tuple[float, float]] = []
    open_start: float | None = None

    for line in stderr_text.splitlines():
        start_match = _SILENCE_START_PATTERN.search(line)
        if start_match:
            open_start = float(start_match.group(1))
            continue
        end_match = _SILENCE_END_PATTERN.search(line)
        if end_match and open_start is not None:
            silence_end = float(end_match.group(1))
            periods.append((open_start, silence_end))
            open_start = None

    return periods


def analyze_audio_silence(
    audio_path: str,
    *,
    noise_db: float = -35.0,
    min_silence_duration_seconds: float = 0.5,
) -> SilenceAnalysis:
    total_duration_seconds = get_audio_duration_seconds(audio_path)
    if total_duration_seconds <= 0:
        return SilenceAnalysis(0.0, 0.0, 0.0, 1.0)

    stderr_text = run_ffmpeg_silencedetect(
        audio_path,
        noise_db=noise_db,
        min_silence_duration_seconds=min_silence_duration_seconds,
    )
    silent_duration_seconds = sum(
        end - start for start, end in parse_silence_periods(stderr_text)
    )
    silent_duration_seconds = min(silent_duration_seconds, total_duration_seconds)
    speech_duration_seconds = max(total_duration_seconds - silent_duration_seconds, 0.0)
    silent_ratio = silent_duration_seconds / total_duration_seconds
    return SilenceAnalysis(
        total_duration_seconds=total_duration_seconds,
        silent_duration_seconds=silent_duration_seconds,
        speech_duration_seconds=speech_duration_seconds,
        silent_ratio=silent_ratio,
    )


def is_mostly_silent(analysis: SilenceAnalysis, silent_ratio_threshold: float) -> bool:
    return analysis.silent_ratio >= silent_ratio_threshold


def detect_speech_regions(
    audio_path: str,
    *,
    noise_db: float = -35.0,
    min_silence_duration_seconds: float = 0.5,
) -> list[tuple[float, float]]:
    total_duration_seconds = get_audio_duration_seconds(audio_path)
    stderr_text = run_ffmpeg_silencedetect(
        audio_path,
        noise_db=noise_db,
        min_silence_duration_seconds=min_silence_duration_seconds,
    )
    silence_periods = parse_silence_periods(stderr_text)
    if not silence_periods:
        return [(0.0, total_duration_seconds)]

    speech_regions: list[tuple[float, float]] = []
    cursor_seconds = 0.0
    for silence_start, silence_end in sorted(silence_periods):
        if silence_start > cursor_seconds:
            speech_regions.append((cursor_seconds, silence_start))
        cursor_seconds = max(cursor_seconds, silence_end)

    if cursor_seconds < total_duration_seconds:
        speech_regions.append((cursor_seconds, total_duration_seconds))

    return speech_regions


def plan_speech_aware_chunk_schedule(
    total_duration_seconds: float,
    speech_regions: list[tuple[float, float]],
    chunk_duration_minutes: int,
    overlap_seconds: float,
) -> list[ChunkScheduleEntry]:
    chunk_duration_seconds = chunk_duration_minutes * 60
    if not speech_regions:
        return [
            ChunkScheduleEntry(
                chunk_index=0,
                start_offset_seconds=0.0,
                duration_seconds=total_duration_seconds,
            )
        ]

    plans: list[ChunkScheduleEntry] = []
    region_index = 0
    chunk_index = 0

    while region_index < len(speech_regions):
        group_start_seconds, group_end_seconds = speech_regions[region_index]
        region_index += 1

        while region_index < len(speech_regions):
            next_start_seconds, next_end_seconds = speech_regions[region_index]
            candidate_end_seconds = next_end_seconds
            span_seconds = candidate_end_seconds - group_start_seconds
            if span_seconds > chunk_duration_seconds:
                break
            group_end_seconds = candidate_end_seconds
            region_index += 1

        start_offset_seconds = max(
            0.0,
            group_start_seconds - (overlap_seconds if chunk_index > 0 else 0.0),
        )
        end_offset_seconds = min(
            total_duration_seconds,
            group_end_seconds + overlap_seconds,
        )
        duration_seconds = end_offset_seconds - start_offset_seconds
        if duration_seconds <= 0:
            continue

        plans.append(
            ChunkScheduleEntry(
                chunk_index=chunk_index,
                start_offset_seconds=start_offset_seconds,
                duration_seconds=duration_seconds,
            )
        )
        chunk_index += 1

    if not plans:
        return [
            ChunkScheduleEntry(
                chunk_index=0,
                start_offset_seconds=0.0,
                duration_seconds=total_duration_seconds,
            )
        ]

    return plans

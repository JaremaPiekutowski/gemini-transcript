#!/usr/bin/env python3
"""
Rebuild a full transcript from saved chunk .txt files under output/chunks/

Uses the same overlap handling and timestamp shifting as transcribe.transcribe_audio_file().

Optional: run normalize_diarization_with_llm on the merged text (one Gemini call), same as main.py.

Examples:
  All stems under chunks starting with T00, then diarization (no re-transcription):
  uv run python stitch_chunks_from_artifacts.py \\
    --basename-prefix T00 \\
    --normalize-diarization \\
    --final-output output/berlin_2/agentic_newsroom.txt

  Same, but also save pre-diarization merge:
  uv run python stitch_chunks_from_artifacts.py \\
    --basename-prefix T00 \\
    --merged-output output/berlin_2/pre_diarization.txt \\
    --normalize-diarization

  Stitch only (no API), explicit folder order for ### File: names:
  uv run python stitch_chunks_from_artifacts.py \\
    --from-input-folder input/berlin_2 \\
    --merged-output output/berlin_2/prestitch.txt
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai

import config as app_config
from costs import CostAccumulator, format_cost_summary
import transcribe as tr


def log_line(message: str) -> None:
    print(message, flush=True)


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


def collect_media_files(folder: Path) -> list[Path]:
    allowed = tr.AUDIO_EXTENSIONS | tr.VIDEO_EXTENSIONS
    return tr.natural_sort_paths(
        [
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in allowed
        ]
    )


def chunk_step_seconds(chunk_duration_minutes: int, overlap_seconds: float) -> float:
    chunk_seconds = float(chunk_duration_minutes) * 60.0
    return max(chunk_seconds - overlap_seconds, 1.0)


def discover_basenames_from_chunk_artifacts(
    chunks_dir: Path,
    name_prefix: str,
) -> list[str]:
    """
    Collect recording stems that have at least one *_chunk_N.txt file in chunks_dir
    and whose stem starts with name_prefix (e.g. T00).
    """
    basenames: set[str] = set()
    for path in chunks_dir.iterdir():
        if not path.is_file() or not path.name.lower().endswith(".txt"):
            continue
        name = path.name
        marker = "_chunk_"
        idx = name.rfind(marker)
        if idx == -1:
            continue
        number_part = name[idx + len(marker) : -4]
        if not number_part.isdigit():
            continue
        basename = name[:idx]
        if not basename.startswith(name_prefix):
            continue
        basenames.add(basename)
    if not basenames:
        raise SystemExit(
            f"No chunk artifacts found under {chunks_dir} with prefix {name_prefix!r}."
        )
    sorted_paths = tr.natural_sort_paths([Path(stem_path) for stem_path in basenames])
    return [path_item.stem for path_item in sorted_paths]


def list_chunk_files(chunks_dir: Path, basename: str) -> list[tuple[int, Path]]:
    """Return (1-based chunk index from filename, path) sorted by chunk index."""
    found: list[tuple[int, Path]] = []
    prefix = f"{basename}_chunk_"
    for path in chunks_dir.iterdir():
        if not path.is_file():
            continue
        name = path.name
        if not name.startswith(prefix) or not name.lower().endswith(".txt"):
            continue
        number_part = name[len(prefix) : -4]
        if not number_part.isdigit():
            continue
        found.append((int(number_part), path))
    found.sort(key=lambda item: item[0])
    return found


def stitch_tracks_from_chunk_files(
    *,
    chunk_records: list[tuple[int, Path]],
    chunk_duration_minutes: int,
    overlap_seconds: float,
    timestamps_mode: bool,
) -> str:
    if not chunk_records:
        return ""

    numbers = [num for num, _ in chunk_records]
    for expected, actual in enumerate(numbers, start=1):
        if actual != expected:
            raise ValueError(
                f"Chunk sequence gap or misnumbering: expected chunk_{expected}, "
                f"found chunk_{actual} in {chunk_records[expected - 1][1]!s}"
            )

    step = chunk_step_seconds(chunk_duration_minutes, overlap_seconds)
    parts: list[str] = []
    for one_based_index, path in chunk_records:
        chunk_index_zero_based = one_based_index - 1
        start_offset_seconds = chunk_index_zero_based * step
        piece = path.read_text(encoding="utf-8")
        if timestamps_mode:
            piece = tr.adjust_transcript_timestamps(piece, start_offset_seconds)
            piece = tr.strip_chunk_overlap_lines(
                piece,
                chunk_index_zero_based,
                start_offset_seconds,
                overlap_seconds,
                use_timestamps=True,
            )
        parts.append(piece.strip())
    return "\n\n".join(part for part in parts if part)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stitch chunk transcript artifacts (optional: normalize speaker labels via Gemini). "
            "Uses the same chunk merge rules as transcribe.transcribe_audio_file()."
        ),
    )
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=Path("output/chunks"),
        help="Directory containing *_chunk_N.txt files (default: output/chunks)",
    )
    parser.add_argument(
        "--basename-prefix",
        default=None,
        metavar="PREFIX",
        help=(
            "Discover all stems under --chunks-dir that start with PREFIX (e.g. T00) "
            "and have *_chunk_N.txt files; order is natural sort by stem."
        ),
    )
    parser.add_argument(
        "--basename",
        action="append",
        dest="basenames",
        metavar="STEM",
        help="Recording stem as used in artifact names (e.g. T002_20260508). Repeat for several.",
    )
    parser.add_argument(
        "--from-input-folder",
        type=Path,
        help="Folder of media files; stems are taken in the same natural-sorted order as main.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write a single stitched transcript for exactly one --basename.",
    )
    parser.add_argument(
        "--merged-output",
        type=Path,
        help="Write one file with ### File: headers (requires --from-input-folder or multiple --basename).",
    )
    parser.add_argument(
        "--chunk-duration-minutes",
        type=int,
        default=None,
        help=f"Must match transcription run (default: config CHUNK_DURATION_MINUTES={app_config.CHUNK_DURATION_MINUTES})",
    )
    parser.add_argument(
        "--overlap-seconds",
        type=float,
        default=None,
        help=f"Must match transcription run (default: config CHUNK_OVERLAP_SECONDS={app_config.CHUNK_OVERLAP_SECONDS})",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Transcript lines have no [timestamps]; skip adjustment and overlap stripping.",
    )
    parser.add_argument(
        "--skip-missing-chunks",
        action="store_true",
        help="Skip basenames that have no chunk files (e.g. single-request transcription); warn on stderr.",
    )
    parser.add_argument(
        "--normalize-diarization",
        action="store_true",
        help="After stitching, run normalize_diarization_with_llm on the merged text (needs GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--final-output",
        type=Path,
        default=None,
        help=f"Path for text after diarization (default: config TRANSCRIPT_OUTPUT_PATH={app_config.TRANSCRIPT_OUTPUT_PATH!r}).",
    )
    args = parser.parse_args()
    if args.chunk_duration_minutes is None:
        args.chunk_duration_minutes = app_config.CHUNK_DURATION_MINUTES
    if args.overlap_seconds is None:
        args.overlap_seconds = float(app_config.CHUNK_OVERLAP_SECONDS)
    return args


def resolve_basenames(
    arguments: argparse.Namespace,
    chunks_dir: Path,
) -> tuple[list[str], list[Path] | None]:
    if arguments.basename_prefix is not None:
        if arguments.from_input_folder is not None or arguments.basenames:
            raise SystemExit(
                "Use only one source: --basename-prefix OR --from-input-folder OR --basename."
            )
        basenames = discover_basenames_from_chunk_artifacts(chunks_dir, arguments.basename_prefix)
        return basenames, None
    if arguments.from_input_folder is not None:
        folder = arguments.from_input_folder
        if not folder.is_dir():
            raise SystemExit(f"Not a directory: {folder}")
        media_files = collect_media_files(folder)
        if not media_files:
            raise SystemExit(f"No audio/video files in {folder}")
        return [path.stem for path in media_files], media_files
    if arguments.basenames:
        return list(arguments.basenames), None
    raise SystemExit(
        "Provide --basename-prefix, --basename (one or more), or --from-input-folder."
    )


def main() -> None:
    arguments = parse_arguments()
    timestamps_mode = not arguments.plain
    chunks_dir = arguments.chunks_dir
    if not chunks_dir.is_dir():
        raise SystemExit(f"Chunks directory does not exist: {chunks_dir}")

    basenames, media_files = resolve_basenames(arguments, chunks_dir)
    merged_requested = arguments.merged_output is not None
    single_output = arguments.output is not None
    normalize = arguments.normalize_diarization

    if normalize and single_output:
        raise SystemExit("With --normalize-diarization use --final-output for the result, not --output.")
    if single_output and len(basenames) != 1:
        raise SystemExit("--output applies to exactly one --basename.")
    if merged_requested and single_output:
        raise SystemExit("Use either --output or --merged-output, not both.")

    use_section_headers = normalize or merged_requested or len(basenames) > 1
    if len(basenames) > 1 and not merged_requested and not normalize:
        raise SystemExit(
            "Multiple basenames: add --merged-output and/or --normalize-diarization, "
            "or run once per --basename with --output."
        )

    merged_segments: list[str] = []
    single_stitched: str | None = None
    for basename in basenames:
        records = list_chunk_files(chunks_dir, basename)
        if not records:
            message = f"No chunk files for basename {basename!r} under {chunks_dir}"
            if arguments.skip_missing_chunks:
                print(f"Warning: {message}, skipping.", file=sys.stderr)
                continue
            raise SystemExit(
                f"{message}.\n"
                "If this part was transcribed in one API call (short file / chunking off), "
                "there is nothing to stitch; re-transcribe that file or paste text manually."
            )
        text = stitch_tracks_from_chunk_files(
            chunk_records=records,
            chunk_duration_minutes=arguments.chunk_duration_minutes,
            overlap_seconds=arguments.overlap_seconds,
            timestamps_mode=timestamps_mode,
        )
        if use_section_headers:
            display_name = f"{basename}.mp3"
            if media_files is not None:
                for media_path in media_files:
                    if media_path.stem == basename:
                        display_name = media_path.name
                        break
            merged_segments.append(f"\n\n### File: {display_name}\n\n{text}")
        elif single_output:
            out_path = arguments.output
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(text, encoding="utf-8")
            print(f"Wrote {out_path}")
        else:
            single_stitched = text

    if use_section_headers:
        if not merged_segments:
            raise SystemExit("Nothing stitched (all basenames skipped?).")
        full_transcript = "\n".join(merged_segments).strip()
        if merged_requested:
            merged_path = arguments.merged_output
            merged_path.parent.mkdir(parents=True, exist_ok=True)
            merged_path.write_text(full_transcript, encoding="utf-8")
            print(f"Wrote {merged_path}")
        if normalize:
            load_dotenv()
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise SystemExit("Error: set GEMINI_API_KEY in environment or .env for --normalize-diarization.")
            client = genai.Client(api_key=api_key)
            accumulator = CostAccumulator()
            log_line("")
            log_line("[merge] Normalizing speaker labels on merged transcript…")
            normalized = tr.normalize_diarization_with_llm(
                client=client,
                transcript=full_transcript,
                speakers=list(app_config.SPEAKERS),
                additional_info=app_config.ADDITIONAL_INFO,
                model=app_config.GEMINI_MODEL_DIARIZATION,
                max_output_tokens=app_config.MAX_OUTPUT_TOKENS_DIARIZATION,
                thinking_budget=app_config.THINKING_BUDGET_DIARIZATION,
                temperature=app_config.TEMPERATURE_DIARIZATION,
                cost_accumulator=accumulator,
                log=log_line,
            )
            if app_config.PROMPT_TYPE == "plain":
                final_text = tr.process_transcript(normalized, max_segment_duration=30)
            else:
                final_text = normalized
            final_path = arguments.final_output or Path(app_config.TRANSCRIPT_OUTPUT_PATH)
            if final_path.exists() and final_path.is_dir():
                raise SystemExit(
                    f"--final-output / TRANSCRIPT_OUTPUT_PATH must be a file path, not a directory: {final_path}"
                )
            final_path.parent.mkdir(parents=True, exist_ok=True)
            final_path.write_text(final_text, encoding="utf-8")
            log_line(f"Normalized transcript saved → {final_path}")
            print_cost_footer(accumulator)
    elif single_stitched is not None:
        print(single_stitched)


if __name__ == "__main__":
    main()

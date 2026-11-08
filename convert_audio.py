#!/usr/bin/env python3
"""
Audio Format Converter

This script converts audio files between different formats:
- MP4 video files to MP3 audio files
- AAC audio files to MP3 audio files

Supports a single file or batch conversion of multiple files in a folder.

Usage:
    python convert_audio.py
"""

import os
from pathlib import Path
from moviepy import VideoFileClip
from pydub import AudioSegment

# Import configuration
try:
    from config_convert_audio import (
        INPUT_PATH,
        OUTPUT_FOLDER,
        CONVERSION_TYPE,
        MP3_BITRATE,
    )
except ImportError:
    # Default configuration if config file doesn't exist
    INPUT_PATH = "input/stach"
    OUTPUT_FOLDER = "input"
    CONVERSION_TYPE = "mp4_to_mp3"
    MP3_BITRATE = "192k"


def mp4_to_mp3(mp4_path: str, mp3_path: str) -> None:
    """
    Convert MP4 video file to MP3 audio file.

    Args:
        mp4_path (str): Path to input MP4 file
        mp3_path (str): Path to output MP3 file
    """
    try:
        print(f"Converting {mp4_path} to {mp3_path}...")
        video = VideoFileClip(mp4_path)
        audio = video.audio
        audio.write_audiofile(mp3_path)
        audio.close()
        video.close()
        print(f"✓ Successfully converted to {mp3_path}")
    except Exception as e:
        print(f"✗ Error converting {mp4_path}: {e}")


def aac_to_mp3(aac_path: str, mp3_path: str, bitrate: str = "192k") -> None:
    """
    Convert AAC audio file to MP3 audio file.

    Args:
        aac_path (str): Path to input AAC file
        mp3_path (str): Path to output MP3 file
        bitrate (str): MP3 bitrate (default: "192k")
    """
    try:
        print(f"Converting {aac_path} to {mp3_path}...")
        audio = AudioSegment.from_file(aac_path, format="aac")
        audio.export(mp3_path, format="mp3", bitrate=bitrate)
        print(f"✓ Successfully converted to {mp3_path}")
    except Exception as e:
        print(f"✗ Error converting {aac_path}: {e}")


def convert_mp4_folder(input_folder: str, output_folder: str) -> None:
    """
    Convert one MP4 file or all MP4 files in a folder to MP3.

    Args:
        input_folder (str): Path to an MP4 file or folder with MP4 files
        output_folder (str): Path to output folder
    """
    input_path = Path(input_folder)
    if input_path.is_file():
        if input_path.suffix.lower() != ".mp4":
            print(f"Unsupported file type: {input_path.suffix}")
            return
        os.makedirs(output_folder, exist_ok=True)
        mp3_path = os.path.join(output_folder, input_path.stem + ".mp3")
        mp4_to_mp3(str(input_path), mp3_path)
        return

    mp4_files = list(input_path.glob("*.mp4"))

    if not mp4_files:
        print(f"No MP4 files found in {input_folder}")
        return

    os.makedirs(output_folder, exist_ok=True)

    print(f"Found {len(mp4_files)} MP4 file(s) to convert")

    for mp4_file in mp4_files:
        mp3_filename = mp4_file.stem + ".mp3"
        mp3_path = os.path.join(output_folder, mp3_filename)
        mp4_to_mp3(str(mp4_file), mp3_path)


def convert_aac_folder(input_folder: str, output_folder: str, bitrate: str = None) -> None:
    """
    Convert one AAC file or all AAC files in a folder (recursively) to MP3.

    Args:
        input_folder (str): Path to an AAC file or folder with AAC files
        output_folder (str): Path to output folder
        bitrate (str): MP3 bitrate (default: from config or "192k")
    """
    if bitrate is None:
        bitrate = MP3_BITRATE
    input_path = Path(input_folder)
    if input_path.is_file():
        if input_path.suffix.lower() != ".aac":
            print(f"Unsupported file type: {input_path.suffix}")
            return
        os.makedirs(output_folder, exist_ok=True)
        mp3_path = os.path.join(output_folder, input_path.stem + ".mp3")
        aac_to_mp3(str(input_path), mp3_path, bitrate)
        return

    aac_files = list(input_path.rglob("*.aac"))

    if not aac_files:
        print(f"No AAC files found in {input_folder}")
        return

    os.makedirs(output_folder, exist_ok=True)

    print(f"Found {len(aac_files)} AAC file(s) to convert")

    for aac_file in aac_files:
        mp3_filename = aac_file.stem + ".mp3"
        # Preserve subdirectory structure
        relative_path = aac_file.relative_to(input_path)
        output_subfolder = os.path.join(output_folder, relative_path.parent)
        os.makedirs(output_subfolder, exist_ok=True)

        mp3_path = os.path.join(output_subfolder, mp3_filename)
        aac_to_mp3(str(aac_file), mp3_path, bitrate)


def auto_detect_and_convert(input_path: str, output_folder: str, bitrate: str = None) -> None:
    """
    Automatically detect file types and convert accordingly.

    Args:
        input_path (str): Path to file or folder
        output_folder (str): Path to output folder
    """
    input_path_obj = Path(input_path)

    if input_path_obj.is_file():
        # Single file conversion
        if input_path_obj.suffix.lower() == ".mp4":
            mp3_filename = input_path_obj.stem + ".mp3"
            mp3_path = os.path.join(output_folder, mp3_filename)
            os.makedirs(output_folder, exist_ok=True)
            mp4_to_mp3(str(input_path_obj), mp3_path)
        elif input_path_obj.suffix.lower() == ".aac":
            mp3_filename = input_path_obj.stem + ".mp3"
            mp3_path = os.path.join(output_folder, mp3_filename)
            os.makedirs(output_folder, exist_ok=True)
            if bitrate is None:
                bitrate = MP3_BITRATE
            aac_to_mp3(str(input_path_obj), mp3_path, bitrate)
        else:
            print(f"Unsupported file type: {input_path_obj.suffix}")
    else:
        # Folder conversion - try both formats
        if bitrate is None:
            bitrate = MP3_BITRATE
        convert_mp4_folder(input_path, output_folder)
        convert_aac_folder(input_path, output_folder, bitrate)


def main():
    """Main function."""
    print("="*60)
    print("Audio Format Converter")
    print("="*60)

    if CONVERSION_TYPE == "mp4_to_mp3":
        convert_mp4_folder(INPUT_PATH, OUTPUT_FOLDER)
    elif CONVERSION_TYPE == "aac_to_mp3":
        convert_aac_folder(INPUT_PATH, OUTPUT_FOLDER)
    elif CONVERSION_TYPE == "auto":
        auto_detect_and_convert(INPUT_PATH, OUTPUT_FOLDER)
    else:
        print(f"Unknown conversion type: {CONVERSION_TYPE}")
        print("Available options: 'mp4_to_mp3', 'aac_to_mp3', 'auto'")
        return

    print("\n" + "="*60)
    print("Conversion complete!")
    print("="*60)


if __name__ == "__main__":
    main()

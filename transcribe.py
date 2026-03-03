#!/usr/bin/env python3
"""
Long file transcript with Gemini 2.5

This script transcribes audio files using Google's Gemini 2.5 API. It supports:
- Plain text and timestamped transcripts
- Speaker identification
- Audio chunking for long recordings (splits into configurable segments)

See: https://www.youtube.com/watch?v=LMhe2egLsrQ

For chunking support, install ffmpeg:
- On Ubuntu/Debian: sudo apt-get install ffmpeg
- On macOS: brew install ffmpeg
- On Windows: download from https://ffmpeg.org/

Note: This script is compatible with Python 3.13+. No additional Python packages needed for chunking!
"""

import json
import os
import re
import shutil
import subprocess
import tempfile

from dotenv import load_dotenv
from jinja2 import Template
from google import genai
from moviepy import VideoFileClip
from pathlib import Path
from pytubefix import YouTube

# Import configuration
from config_transcribe import (
    MODE,
    PROMPT_TYPE,
    SPEAKERS,
    INPUT_FILE,
    OUTPUT_FILE,
    INPUT_FOLDER,
    OUTPUT_FOLDER,
    YOUTUBE_LINK,
    YOUTUBE_TITLE,
    USE_CHUNKING,
    CHUNK_DURATION_MINUTES,
)

# Load environment variables
load_dotenv()

# Initialize Gemini client
client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))

# MIME type mapping
MIME_TYPE_MAP = {
    # Audio formats
    '.m4a': 'audio/m4a',
    '.mp3': 'audio/mpeg',
    '.wav': 'audio/wav',
    '.ogg': 'audio/ogg',
    '.flac': 'audio/flac',
    '.aac': 'audio/aac',
    '.wma': 'audio/x-ms-wma',
    '.opus': 'audio/opus',
    '.webm': 'audio/webm',
    '.aiff': 'audio/aiff',
    '.ape': 'audio/x-ape',
    '.amr': 'audio/amr',

    # Video formats (in case you want to support video transcription)
    '.mp4': 'video/mp4',
    '.mov': 'video/quicktime',
    '.avi': 'video/x-msvideo',
    '.mkv': 'video/x-matroska',
    '.flv': 'video/x-flv',
    '.wmv': 'video/x-ms-wmv',
    '.webm': 'video/webm',

    # Other common formats
    '.pdf': 'application/pdf',
    '.txt': 'text/plain',
    '.json': 'application/json',
    '.xml': 'application/xml',
}


def set_mime_type(input_file):
    """Determine MIME type from file extension."""
    _, ext = os.path.splitext(input_file)
    mime_type = MIME_TYPE_MAP.get(ext, "audio/mp3")
    return mime_type


def mp4_to_mp3(mp4_path, mp3_path):
    """Convert MP4 video file to MP3 audio file."""
    video = VideoFileClip(mp4_path)
    audio = video.audio
    audio.write_audiofile(mp3_path)
    audio.close()
    video.close()


def timestamp_to_seconds(ts_str):
    """
    Converts an HH:MM:SS or MM:SS timestamp string to total seconds.

    Args:
        ts_str (str): Timestamp string in HH:MM:SS or MM:SS format.

    Returns:
        int or None: Total seconds from midnight, or None if parsing fails.
    """
    try:
        # Remove milliseconds if present
        ts_str = ts_str.split('.')[0]
        # Split timestamp into parts
        parts = list(map(int, ts_str.split(':')))

        if len(parts) == 3:  # HH:MM:SS format
            h, m, s = parts
            return h * 3600 + m * 60 + s
        elif len(parts) == 2:  # MM:SS format
            m, s = parts
            return m * 60 + s
        else:
            # Invalid number of parts
            return None
    except (ValueError, AttributeError, IndexError):
        # Return None if parsing fails for any reason
        return None


def seconds_to_timestamp(total_seconds):
    """
    Converts total seconds to an HH:MM:SS timestamp string.

    Args:
        total_seconds (int): Total seconds from midnight.

    Returns:
        str: Timestamp string in HH:MM:SS format.
    """
    if total_seconds is None or total_seconds < 0:
        total_seconds = 0  # Default to 0 if input is invalid or negative
    # Calculate hours, minutes, and seconds
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    # Format as HH:MM:SS with leading zeros
    return f"{int(hours):02}:{int(minutes):02}:{int(seconds):02}"


def get_audio_duration(audio_file_path):
    """
    Get the duration of an audio file using ffprobe.

    Args:
        audio_file_path (str): Path to the audio file

    Returns:
        float: Duration in seconds
    """
    # First try with -show_format
    cmd = [
        'ffprobe',
        '-v', 'quiet',
        '-print_format', 'json',
        '-show_format',
        audio_file_path
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    # Check if command succeeded
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed with return code {result.returncode}. Error: {result.stderr}")

    # Parse JSON output
    try:
        info = json.loads(result.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Failed to parse ffprobe JSON output. Output: {result.stdout}. Error: {e}")

    # Try to get duration from format
    if 'format' in info and 'duration' in info['format']:
        duration = float(info['format']['duration'])
        return duration

    # Fallback: try to get duration from streams
    cmd_streams = [
        'ffprobe',
        '-v', 'quiet',
        '-print_format', 'json',
        '-show_streams',
        '-select_streams', 'a:0',  # Select first audio stream
        audio_file_path
    ]

    result_streams = subprocess.run(cmd_streams, capture_output=True, text=True)
    if result_streams.returncode == 0:
        try:
            info_streams = json.loads(result_streams.stdout)
            if 'streams' in info_streams and len(info_streams['streams']) > 0:
                stream = info_streams['streams'][0]
                if 'duration' in stream:
                    duration = float(stream['duration'])
                    return duration
        except (json.JSONDecodeError, KeyError, ValueError):
            pass

    # If all else fails, raise an informative error
    raise RuntimeError(
        f"Could not determine audio duration. "
        f"Format output: {result.stdout}. "
        f"File path: {audio_file_path}. "
        f"Please check if the file exists and is a valid audio/video file."
    )


def split_audio_into_chunks(audio_file_path, chunk_duration_minutes=30):
    """
    Splits an audio file into chunks of specified duration using ffmpeg.
    Compatible with Python 3.13+ (no audioop dependency).

    Args:
        audio_file_path (str): Path to the audio file
        chunk_duration_minutes (int): Duration of each chunk in minutes

    Returns:
        list: List of tuples containing (chunk_file_path, start_time_seconds)
    """
    # Get total duration using ffprobe
    total_duration_seconds = get_audio_duration(audio_file_path)

    # Calculate chunk duration in seconds
    chunk_duration_seconds = chunk_duration_minutes * 60

    # Create temporary directory for chunks
    temp_dir = tempfile.mkdtemp(prefix="audio_chunks_")

    chunks = []
    start_seconds = 0
    chunk_index = 0

    # Get file extension
    file_extension = os.path.splitext(audio_file_path)[1]

    while start_seconds < total_duration_seconds:
        duration = min(chunk_duration_seconds, total_duration_seconds - start_seconds)

        # Generate chunk file path
        chunk_file_path = os.path.join(temp_dir, f"chunk_{chunk_index:03d}{file_extension}")

        # Use ffmpeg to extract chunk
        # Move -ss before -i for more accurate seeking (works better with -c copy)
        cmd = [
            'ffmpeg',
            '-ss', str(start_seconds),  # Start time (before -i for input seeking)
            '-i', audio_file_path,
            '-t', str(duration),        # Duration
            '-c', 'copy',               # Copy codec (fast, no re-encoding)
            '-y',                       # Overwrite output file
            chunk_file_path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, check=False)

        # If copy fails, try with re-encoding (slower but more reliable)
        if result.returncode != 0:
            print(f"Warning: Copy mode failed for chunk {chunk_index}, trying re-encoding...")
            cmd_reencode = [
                'ffmpeg',
                '-ss', str(start_seconds),
                '-i', audio_file_path,
                '-t', str(duration),
                '-acodec', 'libmp3lame',  # Re-encode with MP3 codec
                '-y',
                chunk_file_path
            ]
            result = subprocess.run(cmd_reencode, capture_output=True, text=True, check=True)
            if result.returncode != 0:
                print(f"Error: Re-encoding failed for chunk {chunk_index}")
                print(result.stderr)
                continue
            else:
                print(f"Chunk {chunk_index} re-encoded successfully")

        # Store chunk info (path and start time in seconds)
        chunks.append((chunk_file_path, start_seconds))

        start_seconds += duration
        chunk_index += 1

    print(f"Split audio into {len(chunks)} chunks in {temp_dir}")
    return chunks


def adjust_transcript_timestamps(transcript_text, offset_seconds):
    """
    Adjusts all timestamps in a transcript by adding an offset.

    Args:
        transcript_text (str): The transcript text with timestamps
        offset_seconds (float): Number of seconds to add to each timestamp

    Returns:
        str: Transcript with adjusted timestamps
    """
    # Pattern to match timestamps like [00:00:00] or [00:00]
    timestamp_pattern = re.compile(r'\[((?:\d{2}:)?\d{2}:\d{2}(?:\.\d+)?)\]')

    def adjust_timestamp(match):
        ts_str = match.group(1)
        # Convert to seconds
        original_seconds = timestamp_to_seconds(ts_str)
        if original_seconds is None:
            return match.group(0)  # Return original if parsing fails

        # Add offset
        adjusted_seconds = original_seconds + offset_seconds

        # Convert back to timestamp
        adjusted_ts = seconds_to_timestamp(adjusted_seconds)
        return f"[{adjusted_ts}]"

    # Replace all timestamps
    adjusted_transcript = timestamp_pattern.sub(adjust_timestamp, transcript_text)
    return adjusted_transcript


def cleanup_chunks(chunk_paths):
    """
    Removes temporary chunk files and their directory.

    Args:
        chunk_paths (list): List of tuples containing (chunk_file_path, start_time)
    """
    if not chunk_paths:
        return

    # Get the directory from the first chunk
    temp_dir = os.path.dirname(chunk_paths[0][0])

    # Remove the entire temporary directory
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
        print(f"Cleaned up temporary chunks from {temp_dir}")


def process_transcript(input_text, max_segment_duration=30):
    """
    Processes transcript text to join lines based on speaker and time.

    Joins consecutive lines if the speaker is the same AND the time elapsed
    since the start of the current segment is within max_segment_duration.
    Starts a new segment if the speaker changes OR the time limit is exceeded.
    Includes non-dialogue lines (like [MUSIC]) as separate lines.

    Args:
        input_text (str): The raw transcript text (multiline string).
        max_segment_duration (int): Maximum duration in seconds for a single
                                     speaker's segment before forcing a new
                                     timestamp. Defaults to 30.

    Returns:
        str: The processed transcript text as a multiline string.
    """
    # Use splitlines() for more robust handling of different newline characters
    lines = input_text.strip().splitlines()
    output_lines = []  # List to store the processed output lines

    # Variables to keep track of the current segment being built
    current_segment_start_ts_str = None  # Timestamp string of the segment start
    current_segment_start_seconds = None  # Timestamp in seconds of the segment start
    current_speaker = None  # Speaker of the current segment
    current_text_parts = []  # List of text pieces in the current segment

    # Capture timestamp [HH:MM:SS] or [MM:SS], speaker, and text content.
    line_regex = re.compile(r'^\[((?:\d{2}:)?\d{2}:\d{2}(?:\.\d+)?)\]\s*([^:]+?):\s*(.*)$')

    for i, line in enumerate(lines):
        line = line.strip()  # Remove leading/trailing whitespace
        if not line:
            continue  # Skip empty lines

        match = line_regex.match(line)

        if not match:
            # Handle non-standard lines
            if current_speaker is not None:
                segment_text = ' '.join(filter(None, current_text_parts))
                output_lines.append(f"[{current_segment_start_ts_str}] {current_speaker}: {segment_text}")
                current_speaker = None
                current_text_parts = []
                current_segment_start_ts_str = None
                current_segment_start_seconds = None
            output_lines.append(line)
            continue

        # Process standard dialogue lines
        ts_str, speaker, text = match.groups()
        speaker = speaker.strip()
        text = text.strip()
        # Use the updated function to parse timestamp
        current_seconds = timestamp_to_seconds(ts_str)

        if current_seconds is None:
            print(f"Warning: Skipping line {i+1} due to invalid timestamp format: {line}")
            continue

        # Logic to decide whether to start a new segment
        start_new_segment = False
        if current_speaker is None:
            start_new_segment = True
        elif speaker != current_speaker:
            start_new_segment = True
        elif current_segment_start_seconds is not None and \
             current_seconds - current_segment_start_seconds > max_segment_duration:
            start_new_segment = True

        # Process based on the decision
        if start_new_segment:
            if current_speaker is not None:
                segment_text = ' '.join(filter(None, current_text_parts))
                output_lines.append(f"[{current_segment_start_ts_str}] {current_speaker}: {segment_text}")

            # Use seconds_to_timestamp to ensure consistent HH:MM:SS output format
            current_segment_start_ts_str = seconds_to_timestamp(current_seconds)
            current_segment_start_seconds = current_seconds
            current_speaker = speaker
            current_text_parts = [text]
        else:
            # Continue the current segment
            if text:
                current_text_parts.append(text)

    # Finalize the very last segment
    if current_speaker is not None:
        segment_text = ' '.join(filter(None, current_text_parts))
        output_lines.append(f"[{current_segment_start_ts_str}] {current_speaker}: {segment_text}")

    return "\n".join(output_lines)


# Prompt templates
prompt_template_timestamps_content = """Generate a transcript of the audio. Include timestamps and identify speakers.

eg:
[00:00] Brady: Hello there.
[00:02] Tim: Hi Brady.

It is important to include the correct speaker names. Use the names you identified earlier. If you really don't know the speaker's name, identify them with a letter of the alphabet, eg there may be an unknown speaker 'A' and another unknown speaker 'B'.

In this case:
{% if speakers %}
Speakers are:
{% for speaker in speakers %}- {{ speaker }}{% if not loop.last %}\n{% endif %}{% endfor %}
{% else %}
Speakers unknown.
{% endif %}

If there is music or a short jingle playing, signify like so:
[01:02] [MUSIC] or [01:02] [JINGLE]

If you can identify the name of the music or jingle playing then use that instead, eg:
[01:02] [Firework by Katy Perry] or [01:02] [The Sofa Shop jingle]

If there is some other sound playing try to identify the sound, eg:
[01:02] [Bell ringing]

Each individual caption should be quite short, a few short sentences at most.

Signify the end of the episode with [END].

Don't use any markdown formatting, like bolding or italics.

Transcribe in the language of the audio.

It is important that you use the correct words and spell everything correctly. Use the context of the audio to help.
If the hosts discuss something like a movie, book or person, make sure the movie, book, or person name is spelled correctly."""

prompt_template_plain_content = """Generate a transcript of the audio.
In this case:
{% if speakers %}
Identify speakers.
It is important to include the correct speaker names. Use the names you identified earlier. If you really don't know the speaker's name, identify them with a letter of the alphabet, eg there may be an unknown speaker 'A' and another unknown speaker 'B'.
Speakers are:
{% for speaker in speakers %}- {{ speaker }}{% if not loop.last %}\n{% endif %}{% endfor %}
{% endif %}

Don't use any markdown formatting, like bolding or italics.

Transcribe in the language of the audio.

It is important that you use the correct words and spell everything correctly. Use the context of the audio to help.
If the hosts discuss something like a movie, book or person, make sure the movie, book, or person name is spelled correctly."""

prompt_template_timestamps = Template(prompt_template_timestamps_content)
prompt_template_plain = Template(prompt_template_plain_content)


def sanitize_filename(filename):
    """Sanitize filename for safe file system usage."""
    return "".join(c if c.isalnum() or c in " ._-" else "_" for c in filename)


def get_audio_from_youtube(youtube_link: str, output_path: str) -> str:
    """
    Download audio from YouTube link and save to output_path.

    Args:
        youtube_link (str): YouTube video URL
        output_path (str): Directory to save audio file

    Returns:
        str: Path to downloaded audio file
    """
    try:
        os.makedirs(output_path, exist_ok=True)
        yt = YouTube(youtube_link)
        print(f'Title: {yt.title}')
        print(f'Views: {yt.views}')
        audio_stream = yt.streams.get_audio_only()
        audio_file = os.path.join(output_path, "yt_audio.mp3")
        audio_stream.download(output_path=output_path, filename="yt_audio.mp3")
        print(f"Audio saved to {audio_file}")
        return audio_file
    except Exception as e:
        raise RuntimeError(f"Error downloading audio from YouTube: {e}")


def transcribe_single_file(input_file, output_file, prompt, mime_type, use_chunking, chunk_duration_minutes):
    """
    Transcribe a single audio/video file.

    Args:
        input_file (str): Path to input file
        output_file (str): Path to output transcript file
        prompt (str): Prompt for transcription
        mime_type (str): MIME type of the file
        use_chunking (bool): Whether to use chunking
        chunk_duration_minutes (int): Chunk duration in minutes

    Returns:
        str: Transcribed text
    """
    if use_chunking:
        # Split audio into chunks
        print(f"Splitting audio into {chunk_duration_minutes}-minute chunks...")
        chunks = split_audio_into_chunks(input_file, chunk_duration_minutes)
        print(f"Created {len(chunks)} chunks")

        # Process each chunk
        all_transcripts = []

        for idx, (chunk_path, start_time) in enumerate(chunks):
            print(f"\nProcessing chunk {idx + 1}/{len(chunks)} (starting at {seconds_to_timestamp(int(start_time))})")

            # Upload chunk
            uploaded_chunk = client.files.upload(
                file=chunk_path,
                config={"mime_type": mime_type}
            )

            # Generate transcript for chunk
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[prompt, uploaded_chunk],
            )

            chunk_transcript = response.text if response.text is not None else "No transcript generated"

            # Save chunk transcript
            os.makedirs("output/chunks", exist_ok=True)
            chunk_output_file = f"output/chunks/{os.path.basename(input_file)}_chunk_{idx + 1}.txt"
            with open(chunk_output_file, "w", encoding="utf-8") as f:
                f.write(chunk_transcript)

            # Adjust timestamps if present
            if PROMPT_TYPE == "timestamps":
                chunk_transcript = adjust_transcript_timestamps(chunk_transcript, start_time)

            all_transcripts.append(chunk_transcript)
            print(f"Chunk {idx + 1} transcribed successfully")

        # Join all transcripts
        response_text = "\n\n".join(all_transcripts)

        # Clean up temporary chunk files
        cleanup_chunks(chunks)

    else:
        # Original single-file processing
        print("Uploading entire file...")
        uploaded_file = client.files.upload(
            file=input_file,
            config={"mime_type": mime_type}
        )

        print("Generating transcript...")
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt, uploaded_file],
        )

        response_text = response.text

    return response_text


def transcribe_folder(input_folder, output_folder, prompt, use_chunking, chunk_duration_minutes):
    """
    Transcribe all audio files in a folder.

    Args:
        input_folder (str): Path to input folder
        output_folder (str): Path to output folder
        prompt (str): Prompt for transcription
        use_chunking (bool): Whether to use chunking
        chunk_duration_minutes (int): Chunk duration in minutes
    """
    os.makedirs(output_folder, exist_ok=True)

    # Supported audio extensions
    audio_extensions = {'.mp3', '.m4a', '.wav', '.ogg', '.flac', '.aac', '.wma', '.opus', '.webm', '.aiff'}

    # Find all audio files
    input_path = Path(input_folder)
    audio_files = [f for f in input_path.iterdir() if f.suffix.lower() in audio_extensions]

    if not audio_files:
        print(f"No audio files found in {input_folder}")
        return

    print(f"Found {len(audio_files)} audio file(s) to transcribe")

    total_tokens = 0

    for audio_file in audio_files:
        print(f"\n{'='*60}")
        print(f"Processing: {audio_file.name}")
        print(f"{'='*60}")

        mime_type = set_mime_type(str(audio_file))

        # Generate output filename
        audio_name = audio_file.stem
        output_file = os.path.join(output_folder, f"{audio_name}_transcript.txt")

        try:
            response_text = transcribe_single_file(
                str(audio_file),
                output_file,
                prompt,
                mime_type,
                use_chunking,
                chunk_duration_minutes
            )

            # Save transcript
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(response_text)

            print(f"✓ Transcript saved to {output_file}")

        except Exception as e:
            print(f"✗ Error processing {audio_file.name}: {e}")
            continue

    print(f"\n{'='*60}")
    print("Folder transcription complete!")
    print(f"{'='*60}")


def main():
    """Main transcription function."""
    # Select prompt template
    if PROMPT_TYPE == "plain":
        used_prompt = prompt_template_plain
    else:
        used_prompt = prompt_template_timestamps

    # Render the prompt
    prompt = used_prompt.render(speakers=SPEAKERS)

    # Process based on mode
    if MODE == "folder":
        # Transcribe all files in folder
        transcribe_folder(
            INPUT_FOLDER,
            OUTPUT_FOLDER,
            prompt,
            USE_CHUNKING,
            CHUNK_DURATION_MINUTES
        )

    elif MODE == "youtube":
        # Download audio from YouTube and transcribe
        print(f"Downloading audio from YouTube: {YOUTUBE_LINK}")
        audio_file = get_audio_from_youtube(YOUTUBE_LINK, "input")

        # Generate output filename from title
        safe_title = sanitize_filename(YOUTUBE_TITLE.strip().lower()[:50].replace(" ", "_"))
        output_file = f"output/{safe_title}.txt"

        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        # Transcribe the downloaded audio
        response_text = transcribe_single_file(
            audio_file,
            output_file,
            prompt,
            "audio/mp3",
            USE_CHUNKING,
            CHUNK_DURATION_MINUTES
        )

        # Save transcript
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(response_text)

        print(f"\nTranscript saved to {output_file}")

    else:  # MODE == "file"
        # Single file transcription
        mime_type = set_mime_type(INPUT_FILE)
        input_file = INPUT_FILE

        # Convert video to audio if needed
        if mime_type == "video/mp4":
            output_file = INPUT_FILE.replace(".mp4", ".mp3").replace("input/video", "input/")
            # Ensure output directory exists
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            print(f"Converting {INPUT_FILE} to {output_file}...")
            mp4_to_mp3(INPUT_FILE, output_file)
            input_file = output_file
            mime_type = "audio/mp3"

        # Ensure output directory exists
        os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
        if USE_CHUNKING:
            os.makedirs("output/chunks", exist_ok=True)

        # Transcribe the file
        response_text = transcribe_single_file(
            input_file,
            OUTPUT_FILE,
            prompt,
            mime_type,
            USE_CHUNKING,
            CHUNK_DURATION_MINUTES
        )

        print("\nTranscription complete!")

        # Process and save transcript
        if used_prompt == prompt_template_plain:
            processed_transcript = process_transcript(response_text, max_segment_duration=30)
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                f.write(processed_transcript)
        else:
            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                f.write(response_text)

        print(f"Transcript saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

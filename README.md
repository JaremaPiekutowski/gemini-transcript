# Gemini Transcript - Audio/Video Transcription and Analysis Tools

A set of tools for transcribing audio/video files and generating meeting notes using Google Gemini API.

## 📋 Table of Contents

- [Installation](#installation)
- [Configuration](#configuration)
- [Tools](#tools)
  - [transcribe.py](#transcribepy---audiovideo-transcription)
  - [youtube_analyzer.py](#youtube_analyzerpy---youtube-video-analysis)
  - [convert_audio.py](#convert_audiopy---audio-format-conversion)
  - [make_notes.py](#make_notespy---note-generation)
- [Project Structure](#project-structure)

## 🔧 Installation

### Requirements

- Python 3.13+
- ffmpeg (for chunking and audio conversion)
- Google Gemini API key

### Installing Dependencies

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

### Installing ffmpeg

```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg

# Windows
# Download from https://ffmpeg.org/
```

### API Key Configuration

Create a `.env` file in the project root directory:

```bash
GEMINI_API_KEY=your_api_key_here
```

## ⚙️ Configuration

Each script has its own configuration file:

- `config.py` - configuration for `transcribe.py`
- `config_youtube_analyzer.py` - configuration for `youtube_analyzer.py`
- `config_convert_audio.py` - configuration for `convert_audio.py`
- `config_make_notes.py` - configuration for `make_notes.py`

Edit the appropriate configuration file before running the script.

## 🛠️ Tools

### transcribe.py - Audio/Video Transcription

Main tool for transcribing audio and video files with support for:

- Single file transcription
- Batch folder transcription
- YouTube video transcription
- Long recording chunking
- Speaker identification
- Timestamps

#### Operation Modes

**1. Single file transcription** (`MODE = "file"`)

```python
# In config.py:
MODE = "file"
INPUT_FILE = "input/video/webscout_helion.mp4"
OUTPUT_FILE = "output/webscout_helion.txt"
```

```bash
python transcribe.py
```

**2. Multiple files transcription** (`MODE = "folder"`)

```python
# In config.py:
MODE = "folder"
INPUT_FOLDER = "input/dss25"
OUTPUT_FOLDER = "output/dss25"
```

```bash
python transcribe.py
```

**3. YouTube transcription** (`MODE = "youtube"`)

```python
# In config.py:
MODE = "youtube"
YOUTUBE_LINK = "https://youtu.be/xTCd8D8mQsk"
YOUTUBE_TITLE = "Paul Kingsnorth - The Spiritual Cost of the Digital Age"
```

```bash
python transcribe.py
```

#### Configuration Options

- `PROMPT_TYPE`: `"plain"` or `"timestamps"` - transcription type
- `SPEAKERS`: List of speakers (or `None` for automatic identification)
- `USE_CHUNKING`: `True`/`False` - whether to split long recordings into chunks
- `CHUNK_DURATION_MINUTES`: Chunk duration in minutes (default: 8)

#### Examples

**Transcription with timestamps and speaker identification:**

```python
PROMPT_TYPE = "timestamps"
SPEAKERS = ["John Doe", "Jane Smith"]
USE_CHUNKING = True
CHUNK_DURATION_MINUTES = 30
```

**Plain text transcription without chunking:**

```python
PROMPT_TYPE = "plain"
SPEAKERS = None
USE_CHUNKING = False
```

---

### youtube_analyzer.py - YouTube Video Analysis

Analyzes YouTube videos directly from URL, generating content descriptions with timestamps.

#### Configuration

```python
# In config_youtube_analyzer.py:
YOUTUBE_URL = "https://youtu.be/2w82OpqH73w"
OUTPUT_FILE = "output/youtube_analysis.txt"
MODEL_NAME = "gemini-2.0-flash"
```

#### Usage

```bash
python youtube_analyzer.py
```

The script:

1. Analyzes the YouTube video
2. Generates description with timestamps every 30 seconds
3. Creates a brief summary
4. Saves results to file

#### Features

- Automatic detection of whether video has audio
- Description of both visual content and audio
- Timestamps every 30 seconds
- Summary generation

---

### convert_audio.py - Audio Format Conversion

Converts audio files between formats:

- MP4 → MP3 (audio extraction from video)
- AAC → MP3

#### Configuration

```python
# In config_convert_audio.py:
INPUT_PATH = "input/video"  # File or folder
OUTPUT_FOLDER = "input"
CONVERSION_TYPE = "mp4_to_mp3"  # "mp4_to_mp3", "aac_to_mp3", or "auto"
MP3_BITRATE = "192k"  # "192k", "256k", "320k"
```

#### Operation Modes

**1. MP4 → MP3 conversion**

```python
CONVERSION_TYPE = "mp4_to_mp3"
INPUT_PATH = "input/video"  # Folder with MP4 files
```

**2. AAC → MP3 conversion**

```python
CONVERSION_TYPE = "aac_to_mp3"
INPUT_PATH = "input/aac"  # Folder with AAC files (recursive)
```

**3. Auto detection**

```python
CONVERSION_TYPE = "auto"
INPUT_PATH = "input"  # Automatically detects file type
```

#### Usage

```bash
python convert_audio.py
```

#### Features

- Batch processing - convert multiple files at once
- Recursive folder search (for AAC)
- Preserves folder structure
- Configurable MP3 quality (bitrate)

---

### make_notes.py - Meeting Notes Generation

Generates structured meeting notes from transcripts.

#### Operation Modes

**1. Single transcript** (`MODE = "single"`)

```python
# In config_make_notes.py:
MODE = "single"
INPUT_FILE = "output/transcript.txt"
OUTPUT_FILE = "output/notes/note.txt"
DESCRIPTION = "Team meeting on 10.12.2025"
```

```bash
python make_notes.py
```

Generates notes containing:

- Meeting participants
- Discussion flow
- Key takeaways
- Calls to action

**2. Batch processing** (`MODE = "many"`)

```python
# In config_make_notes.py:
MODE = "many"
TRANSCRIPTS_FOLDER = "output/dss25"
OUTPUT_FOLDER = "output/notes"
TRANSCRIPT_METADATA = {
    "transcript1.txt": {
        "author": "John Doe",
        "title": "Presentation Title",
        "description": "Description from conference materials"
    },
    # ...
}
```

```bash
python make_notes.py
```

Generates a Word document (.docx) with reports for all transcripts.

#### Features

- Automatic participant identification
- Structured notes
- Batch processing with metadata
- Word (.docx) export for multiple transcripts

---

## 📁 Project Structure

```
gemini-transcript/
├── config.py                    # Configuration for transcribe.py
├── config_youtube_analyzer.py   # Configuration for youtube_analyzer.py
├── config_convert_audio.py      # Configuration for convert_audio.py
├── config_make_notes.py         # Configuration for make_notes.py
├── transcribe.py                # Main transcription script
├── youtube_analyzer.py          # YouTube video analysis
├── convert_audio.py             # Audio format conversion
├── make_notes.py                # Note generation
├── .env                         # API key (don't commit!)
├── input/                       # Input files
│   ├── video/                   # Video files
│   └── aac/                     # AAC files
├── output/                      # Output files
│   ├── chunks/                  # Chunks from long recordings
│   └── notes/                   # Generated notes
└── README.md                    # This documentation
```

## 💡 Usage Examples

### Example 1: Long recording transcription with chunking

```python
# config.py
MODE = "file"
INPUT_FILE = "input/long_recording.mp3"
OUTPUT_FILE = "output/long_recording.txt"
PROMPT_TYPE = "timestamps"
USE_CHUNKING = True
CHUNK_DURATION_MINUTES = 30
```

```bash
python transcribe.py
```

### Example 2: Multiple files transcription from folder

```python
# config.py
MODE = "folder"
INPUT_FOLDER = "input/meetings"
OUTPUT_FOLDER = "output/transcripts"
PROMPT_TYPE = "timestamps"
USE_CHUNKING = False
```

```bash
python transcribe.py
```

### Example 3: Full workflow - YouTube → Transcription → Notes

```bash
# 1. YouTube transcription
# config.py: MODE = "youtube"
python transcribe.py

# 2. Generate notes
# config_make_notes.py: MODE = "single", INPUT_FILE = "output/youtube_transcript.txt"
python make_notes.py
```

### Example 4: Conversion and transcription

```bash
# 1. MP4 → MP3 conversion
# config_convert_audio.py: CONVERSION_TYPE = "mp4_to_mp3"
python convert_audio.py

# 2. Transcribe converted files
# config.py: MODE = "folder"
python transcribe.py
```

## 🔍 Troubleshooting

### Issue: KeyError 'format' during chunking

**Solution:** Make sure the audio file is valid and ffprobe can read it. Check if the file exists and if ffmpeg is installed.

### Issue: Error downloading from YouTube

**Solution:** Make sure you have `pytubefix` installed and the YouTube link is correct.

### Issue: Error during audio conversion

**Solution:** 

- For MP4: make sure you have `moviepy` installed
- For AAC: make sure you have `pydub` and ffmpeg installed

### Issue: Missing config_* module

**Solution:** Scripts have built-in default values, but it's recommended to create configuration files for better control.

## 📝 Notes

- All scripts require Gemini API key in `.env` file
- Long recordings may require chunking (default: 8 minutes)
- YouTube transcription automatically downloads audio to `input/` folder
- Configuration files are optional - scripts have default values

## 📄 License

This project is intended for internal use.

## 🤝 Support

If you encounter issues, check:

1. Whether all dependencies are installed
2. Whether `.env` file contains correct API key
3. Whether configuration files are set up correctly
4. Whether ffmpeg is installed (for chunking and conversion)

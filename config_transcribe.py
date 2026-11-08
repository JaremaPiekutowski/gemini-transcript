# Configuration file for transcription
# Deprecated for the main pipeline: use `config.py` and run `python main.py`
# instead. This file is kept for any legacy `python transcribe.py` workflows.

# Transcription mode: "file", "folder", or "youtube"
MODE = "file"

# PROMPT_TYPE = "plain"
PROMPT_TYPE = "timestamps"

SPEAKERS=["Bartek", "Jarema"]
# SPEAKERS = None

# For MODE = "file": single file transcription
INPUT_FILE = "input/bartek_20260611.m4a"
OUTPUT_FILE = "output/bartek_20260611.txt"

# For MODE = "folder": transcribe all audio files in a folder
INPUT_FOLDER = "input/bartki"
OUTPUT_FOLDER = "output/bartki"

# For MODE = "youtube": YouTube video transcription
YOUTUBE_LINK = "https://youtu.be/beGzedi2REY?is=lmQQqjU-zeuxJPvc"
YOUTUBE_TITLE = "Space Cadets - Bronze"

# Chunking configuration
USE_CHUNKING = True  # Set to False to process entire file at once
CHUNK_DURATION_MINUTES = 8  # Duration of each chunk in minutes

# Continue parts
CONTINUE_PARTS = False

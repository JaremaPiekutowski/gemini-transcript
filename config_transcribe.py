# Configuration file for transcription

# Transcription mode: "file", "folder", or "youtube"
MODE = "file"

# PROMPT_TYPE = "plain"
PROMPT_TYPE = "timestamps"

# SPEAKERS=["Jarema Piekutowski", "prof. Mieczysław Muraszkiewicz"]
SPEAKERS = None

# For MODE = "file": single file transcription
INPUT_FILE = "input/video/webscout_helion.mp4"
OUTPUT_FILE = "output/webscout_helion.txt"

# For MODE = "folder": transcribe all audio files in a folder
INPUT_FOLDER = "input/dss25"
OUTPUT_FOLDER = "output/dss25"

# For MODE = "youtube": YouTube video transcription
YOUTUBE_LINK = "https://youtu.be/xTCd8D8mQsk?si=JjV2DUG8P0nPd4sU"
YOUTUBE_TITLE = "Paul Kingsnorth - The Spiritual Cost of the Digital Age"

# Chunking configuration
USE_CHUNKING = True  # Set to False to process entire file at once
CHUNK_DURATION_MINUTES = 8  # Duration of each chunk in minutes

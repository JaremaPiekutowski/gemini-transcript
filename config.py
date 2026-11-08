# Unified configuration for the transcription pipeline (see main.py).

# --- Input / output ---
# Local file path, directory path, or YouTube URL (https://...)
INPUT_PATH = "input/diana_t.WAV"

# When INPUT_PATH is a folder: True = files form one recording (merge transcripts, one diaryzation).
PARTS = True

# Single output .txt path for one file, YouTube, or folder with PARTS=True.
# For folder with PARTS=False: directory where per-file transcripts are written.
TRANSCRIPT_OUTPUT_PATH = "output/diana_t.txt"

SPEAKERS = []
# Map filename -> speakers when transcribing multiple files from a folder.
SPEAKERS_MANY_FILES: dict[str, list[str]] = {
}

# Free-form context for speaker roles, project, meeting type (injected into prompts and diaryzation).
ADDITIONAL_INFO = """"""

MAKE_NOTES = False
NOTES_OUTPUT_PATH = "output/muzeum_20260528_notes.txt"

# LLM pass that normalizes speaker labels across the transcript (normalize_diarization_with_llm).
# Set False to write the raw transcription (after optional plain post-processing) and skip that call.
NORMALIZE_DIARIZATION = False

# Re-run after errors: reuse chunk files, *_full.txt, and pre-diarization checkpoints when inputs and prompts match.
# Set False for a full redo from scratch (or delete output/chunks and *_pre_diarization* next to the transcript).
RESUME_PIPELINE = True

# "timestamps" (line format with [HH:MM:SS] Speaker: ...) or "plain"
PROMPT_TYPE = "plain"

# --- Model and generation ---
# Speech-to-text via the Interactions API (not a free-form prompt).
# https://ai.google.dev/gemini-api/docs/transcribe
GEMINI_MODEL_TRANSCRIPTION = "gemini-3.5-transcribe"
# Speaker normalization / merged diarization fix-up: stronger model recommended, e.g. Pro.
# Maps spk_1 / spk_2 from the transcribe model onto names in SPEAKERS.
GEMINI_MODEL_DIARIZATION = "gemini-3.1-flash-lite"
# Meeting notes when MAKE_NOTES is True (main.py).
GEMINI_MODEL_NOTES = "gemini-3.1-pro-preview"

# BCP-47 hints for gemini-3.5-transcribe. Empty = detect the language automatically.
TRANSCRIPTION_LANGUAGE_CODES: list[str] = []
# "verbatim" keeps fillers. "smart" removes disfluencies and formats for reading.
# Smart cannot be combined with speaker diarization or word timestamps.
TRANSCRIPTION_MODE = "verbatim"
# Label distinct voices (spk_1, spk_2, …). Incompatible with custom vocabulary.
TRANSCRIPTION_DIARIZATION = True
# Extra terms for the speech model. Ignored while diarization or word timestamps are on.
TRANSCRIPTION_CUSTOM_VOCABULARY: list[str] = []

CHUNK_DURATION_MINUTES = 4
CHUNK_OVERLAP_SECONDS = 20
# How many times to call the API for each chunk (or single-file transcription) if the model returns no usable text.
TRANSCRIPTION_MAX_ATTEMPTS = 3
# Do not retry the same model after MALFORMED_RESPONSE with empty output (0 = fast-fail to fallback/skip).
MALFORMED_RESPONSE_MAX_RETRIES = 0
# Hard per-request timeout for one transcription call (seconds).
# gemini-3.5-transcribe holds the HTTP call until the chunk is transcribed.
# None disables timeout.
TRANSCRIPTION_REQUEST_TIMEOUT_SECONDS = 180
# Fallback when the transcribe model returns empty text or times out.
# A non-transcribe model uses the old generate_content prompt. None disables fallback.
GEMINI_MODEL_TRANSCRIPTION_FALLBACK = None
THINKING_BUDGET_TRANSCRIPTION_FALLBACK = 0
# Cap thinking tokens for transcription on Pro models when THINKING_BUDGET_TRANSCRIPTION is -1. None = no cap.
TRANSCRIPTION_THINKING_BUDGET_CAP = 1024

# Skip Gemini for chunks that are mostly silence (local ffmpeg silencedetect).
SKIP_MOSTLY_SILENT_CHUNKS = True
MOSTLY_SILENT_RATIO_THRESHOLD = 0.85
SILENCE_DETECT_NOISE_DB = -35
SILENCE_DETECT_MIN_DURATION_SECONDS = 0.5

# Build chunk boundaries around speech regions instead of fixed wall-clock windows.
USE_SPEECH_AWARE_CHUNKING = False

# If duration fits in one chunk, still use chunking pipeline only when False and you want one API call.
USE_CHUNKING = True
MAX_OUTPUT_TOKENS_TRANSCRIPTION = None
MAX_OUTPUT_TOKENS_DIARIZATION = None
MAX_OUTPUT_TOKENS_NOTES = 8192
# Gemini 2.5 Pro does not allow thinking_budget=0 (thinking cannot be disabled). Use -1 = automatic.
# See https://ai.google.dev/gemini-api/docs/thinking (2.5 Pro: range 128–32768 or -1 default).
THINKING_BUDGET_TRANSCRIPTION = -1
THINKING_BUDGET_DIARIZATION = 8192
THINKING_BUDGET_NOTES = -1
TEMPERATURE_TRANSCRIPTION = 0.3
TEMPERATURE_DIARIZATION = 0.0
TEMPERATURE_NOTES = 0.2

# Pricing (USD per 1M tokens) for the terminal cost estimate.
# These rates are gemini-3.5-transcribe. Diarization and notes use other models, so a mixed run is approximate.
PRICE_INPUT_USD_PER_MILLION = 2.0
PRICE_OUTPUT_USD_PER_MILLION = 12.0
PROMPT_TOKEN_WARN_THRESHOLD = 200_000

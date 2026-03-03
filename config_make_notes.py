# Configuration file for Meeting Notes Generator

# Processing mode: "single" or "many"
MODE = "single"

# For MODE = "single": single transcript processing
INPUT_FILE = "output/nk_rada_101225/nk_rada_all.txt"
OUTPUT_FILE = "output/notes/nk_rada_101225_note.txt"
DESCRIPTION = "Notatka dotyczy spotkania Rady Nowej Konfederacji w dniu 10.12.2025"

# For MODE = "many": batch processing
TRANSCRIPTS_FOLDER = "output/dss25"
OUTPUT_FOLDER = "output/notes"

# Model configuration for batch processing
BATCH_MODEL = "gemini-2.5-flash-preview-05-20"

# Transcript metadata for batch processing
# Add entries for each transcript file you want to process
TRANSCRIPT_METADATA = {
    "Borowiecki_transcript.txt": {
        "author": "Łukasz Borowiecki, CEO 10 Sense",
        "title": "AI Agents for analysing customer interaction",
        "description": "Companies strive to understand their customers..."
    },
    # Add more entries as needed
}

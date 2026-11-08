#!/usr/bin/env python3
"""
Meeting Notes Generator

This script generates structured meeting notes from transcripts using Google's Gemini API.
Supports both single file and batch processing of multiple transcripts.

Usage:
    python make_notes.py
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
import docx

from transcribe import effective_thinking_budget

# Load environment variables
load_dotenv()

# Initialize Gemini client
client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))

# Import configuration
try:
    from config_make_notes import (
        MODE,
        INPUT_FILE,
        OUTPUT_FILE,
        DESCRIPTION,
        TRANSCRIPTS_FOLDER,
        OUTPUT_FOLDER,
        TRANSCRIPT_METADATA,
        BATCH_MODEL,
    )
except ImportError:
    # Default configuration if config file doesn't exist
    MODE = "single"
    INPUT_FILE = "output/nk_rada_101225/nk_rada_all.txt"
    OUTPUT_FILE = "output/notes/nk_rada_101225_note.txt"
    DESCRIPTION = "Notatka dotyczy spotkania Rady Nowej Konfederacji w dniu 10.12.2025"
    TRANSCRIPTS_FOLDER = "output/dss25"
    OUTPUT_FOLDER = "output/notes"
    TRANSCRIPT_METADATA = {}
    BATCH_MODEL = "gemini-2.5-pro"

# System instruction for batch processing
BATCH_SYSTEM_INSTRUCTION = (
    "Jesteś znawcą data science i AI. "
    "Pracujesz dla firmy technologicznej Techlabee.ai."
    "Techlabee.ai specjalizuje się w transformacji biznesowej i usługach opartych na AI,"
    "W tym czatboty AI, analiza danych, automatyzacja itp."
    "Twoim zadaniem jest przygotować raport na podstawie transkrypcji z wystąpienia na konferencji Data Science Summit 2025."
    "Raport powinien zostać napisany po polsku.\n"
    "Formatowanie tekstu:\n"
    "Nie używaj formatowania tekstu. Nie używaj markdowna. Tytuły poszczególnych części zapisuj KAPITALIKAMI. "
    "Raport powinien mieć trzy części: \n"
    "WYSTĄPIENIE: ta część powinna opisywać dokładnie, co mówiła podczas wystąpienia osoba występująca.\n"
    "NAJWAŻNIEJSZE WNIOSKI Z WYSTĄPIENIA: ta część powinna zawierać 5-10 bullet points z najważniejszymi wnioskami.\n"
    "REKOMENDACJE DLA TECHLABEE.AI: ta część powinna zawierać rekomendacje na podstawie wykładu, jakie technologie, narzędzia i sposoby działania warto wdrożyć w Techlabee.ai."
)


def generate_note_from_transcript(
    transcript_text: str,
    *,
    additional_info: str | None = None,
    client: genai.Client | None = None,
    model: str | None = None,
    max_output_tokens: int = 8192,
    thinking_budget: int = -1,
    temperature: float = 0.2,
    cost_accumulator=None,
    log: Callable[[str], None] | None = None,
) -> str:
    """
    Generate a meeting note from a transcript.

    When used from ``main.py``, pass ``client``, ``model``, and ``cost_accumulator``
    for cost tracking.
    """
    def _log(message: str) -> None:
        if log:
            log(message)

    load_dotenv()
    gemini_client = client or genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    model_name = model or "gemini-2.5-pro"

    context = additional_info if additional_info is not None else DESCRIPTION
    prompt = f"""
Na bazie podanego tekstu wygeneruj notatkę.
{context}

Wskaż:
1) uczestników spotkania/rozmowy (o ile możliwa jest ich identyfikacja)
2) przebieg rozmowy
3) najważniejsze wnioski
4) najważniejsze calls to action dla wszystkich stron.
Oto transkrypcja spotkania:
{transcript_text}
"""

    budget = effective_thinking_budget(model_name, thinking_budget)
    note_config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=budget),
        max_output_tokens=max_output_tokens,
        temperature=temperature,
    )
    _log(f"  [meeting_notes] model={model_name}")
    _log(
        "  [meeting_notes] → generate_content (blocking until the model responds; may take minutes)…"
    )
    response = gemini_client.models.generate_content(
        model=model_name,
        contents=[prompt],
        config=note_config,
    )
    if cost_accumulator is not None:
        cost_accumulator.add_from_response("meeting_notes", response)
    if response.usage_metadata:
        md = response.usage_metadata
        _log(
            f"  [meeting_notes] usage: prompt={md.prompt_token_count or 0} "
            f"candidates={md.candidates_token_count or 0}"
        )
    return response.text


def generate_batch_note(transcript_text: str, author: str, title: str, description: str) -> str:
    """
    Generate a structured note for batch processing with metadata.
    
    Args:
        transcript_text (str): The transcript text
        author (str): Author/speaker name
        title (str): Presentation/talk title
        description (str): Description from conference materials
        
    Returns:
        str: Generated note text
    """
    prompt = (
        f"Poniższy tekst to transkrypcja nagrania audio wykładu z konferencji Data Science Summit 2025."
        f"Autor: {author}\n"
        f"Tytuł: {title}\n"
        f"Opis z materiałów konferencyjnych: {description}\n"
        f"Tekst:\n {transcript_text}"
        f"Przygotuj raport na podstawie ww. transkrypcji"
    )
    
    response = client.models.generate_content(
        model=BATCH_MODEL,
        config=types.GenerateContentConfig(
            system_instruction=BATCH_SYSTEM_INSTRUCTION
        ),
        contents=[prompt]
    )
    
    return response.text


def process_single_transcript():
    """Process a single transcript file."""
    print(f"Reading transcript from {INPUT_FILE}...")
    
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        transcript = f.read()
    
    print("Generating note...")
    note = generate_note_from_transcript(transcript, additional_info=DESCRIPTION, client=client)
    
    # Save note
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(note)
    
    print(f"✓ Note saved to {OUTPUT_FILE}")


def process_many_transcripts():
    """Process multiple transcript files and generate a Word document."""
    transcripts_folder = Path(TRANSCRIPTS_FOLDER)
    
    if not transcripts_folder.exists():
        print(f"Error: Folder {TRANSCRIPTS_FOLDER} does not exist")
        return
    
    # Find all transcript files
    transcript_files = list(transcripts_folder.glob("*.txt"))
    
    if not transcript_files:
        print(f"No transcript files found in {TRANSCRIPTS_FOLDER}")
        return
    
    print(f"Found {len(transcript_files)} transcript file(s)")
    
    # Create Word document
    report = docx.Document()
    
    for transcript_file in transcript_files:
        transcript_name = transcript_file.name
        
        print(f"\nProcessing: {transcript_name}")
        
        # Get metadata
        metadata = TRANSCRIPT_METADATA.get(transcript_name, {})
        author = metadata.get("author", "Unknown")
        title = metadata.get("title", transcript_name)
        description = metadata.get("description", "")
        
        # Read transcript
        with open(transcript_file, "r", encoding="utf-8") as f:
            transcript_text = f.read()
        
        # Generate note
        try:
            note = generate_batch_note(transcript_text, author, title, description)
            
            # Add to document
            report.add_heading(f"{title} - {author}", level=1)
            p = report.add_paragraph()
            p.add_run("Opis z materiałów konferencyjnych: ").bold = True
            p.add_run(description)
            report.add_paragraph()
            report.add_paragraph(note)
            
            print(f"✓ Processed {transcript_name}")
            
        except Exception as e:
            print(f"✗ Error processing {transcript_name}: {e}")
            continue
    
    # Save document
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    output_file = os.path.join(OUTPUT_FOLDER, "meeting_notes_report.docx")
    report.save(output_file)
    
    print(f"\n{'='*60}")
    print(f"Report saved to {output_file}")
    print(f"{'='*60}")


def main():
    """Main function."""
    print("="*60)
    print("Meeting Notes Generator")
    print("="*60)
    
    if MODE == "single":
        process_single_transcript()
    elif MODE == "many":
        process_many_transcripts()
    else:
        print(f"Unknown mode: {MODE}")
        print("Available options: 'single', 'many'")
        return
    
    print("\n" + "="*60)
    print("Processing complete!")
    print("="*60)


if __name__ == "__main__":
    main()

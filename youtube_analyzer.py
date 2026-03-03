#!/usr/bin/env python3
"""
YouTube Video Analyzer

This script analyzes YouTube videos using Google's Gemini API. It can:
- Describe video content with timestamps
- Handle videos with or without voice
- Generate summaries

Usage:
    python youtube_analyzer.py
"""

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

# Initialize Gemini client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Import configuration
try:
    from config_youtube_analyzer import (
        MODEL_NAME,
        YOUTUBE_URL,
        OUTPUT_FILE,
        ANALYSIS_PROMPT,
    )
except ImportError:
    # Default configuration if config file doesn't exist
    MODEL_NAME = "gemini-2.0-flash"
    YOUTUBE_URL = "https://youtu.be/2w82OpqH73w"
    OUTPUT_FILE = "output/youtube_analysis.txt"
    ANALYSIS_PROMPT = None

# Default analysis prompt
DEFAULT_ANALYSIS_PROMPT = (
    "What is in the video? If there is no voice, describe just what the video shows. "
    "If there is a voice, describe what is said and what is shown. "
    "The description should be in British English with timestamps each 30 seconds"
)


def analyze_youtube_video(youtube_url: str, prompt: str = None) -> str:
    """
    Analyze a YouTube video using Gemini API.
    
    Args:
        youtube_url (str): YouTube video URL
        prompt (str): Optional custom prompt for analysis
        
    Returns:
        str: Analysis text
    """
    if prompt is None:
        prompt = ANALYSIS_PROMPT if ANALYSIS_PROMPT else DEFAULT_ANALYSIS_PROMPT
    
    print(f"Analyzing YouTube video: {youtube_url}")
    
    # Create YouTube video part
    youtube_file = types.Part.from_uri(
        file_uri=youtube_url,
        mime_type="video/mp4"
    )
    
    # Generate analysis
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[youtube_file, prompt],
    )
    
    return response.text


def summarize_text(text: str) -> str:
    """
    Summarize a text using Gemini API.
    
    Args:
        text (str): Text to summarize
        
    Returns:
        str: Summary text
    """
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            "Summarize in one sentence what is in the video",
            text
        ]
    )
    
    return response.text


def main():
    """Main function."""
    # Analyze video
    analysis = analyze_youtube_video(YOUTUBE_URL)
    
    print("\n" + "="*60)
    print("Video Analysis:")
    print("="*60)
    print(analysis)
    
    # Generate summary
    summary = summarize_text(analysis)
    
    print("\n" + "="*60)
    print("Summary:")
    print("="*60)
    print(summary)
    
    # Save to file
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("VIDEO ANALYSIS\n")
        f.write("="*60 + "\n\n")
        f.write(analysis)
        f.write("\n\n" + "="*60 + "\n")
        f.write("SUMMARY\n")
        f.write("="*60 + "\n\n")
        f.write(summary)
    
    print(f"\nAnalysis saved to {OUTPUT_FILE}")
    
    # Print cost estimate
    # Note: This is approximate as we don't have usage_metadata in all cases
    print("\nNote: Check Gemini API dashboard for actual usage and costs")


if __name__ == "__main__":
    main()

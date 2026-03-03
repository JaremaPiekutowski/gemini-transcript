# Gemini Transcript - Narzędzia do transkrypcji i analizy audio/wideo

Zestaw narzędzi do transkrypcji plików audio/wideo oraz generowania notatek z wykorzystaniem Google Gemini API.

## 📋 Spis treści

- [Instalacja](#instalacja)
- [Konfiguracja](#konfiguracja)
- [Narzędzia](#narzędzia)
  - [transcribe.py](#transcribepy---transkrypcja-audiowideo)
  - [youtube_analyzer.py](#youtube_analyzerpy---analiza-wideo-youtube)
  - [convert_audio.py](#convert_audiopy---konwersja-formatów-audio)
  - [make_notes.py](#make_notespy---generowanie-notatek)
- [Struktura projektu](#struktura-projektu)

## 🔧 Instalacja

### Wymagania

- Python 3.13+
- ffmpeg (dla chunkingu i konwersji audio)
- Klucz API Google Gemini

### Instalacja zależności

```bash
# Używając uv (zalecane)
uv sync

# Lub używając pip
pip install -r requirements.txt
```

### Instalacja ffmpeg

```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg

# macOS
brew install ffmpeg

# Windows
# Pobierz z https://ffmpeg.org/
```

### Konfiguracja API Key

Utwórz plik `.env` w głównym katalogu projektu:

```bash
GEMINI_API_KEY=twoj_klucz_api_tutaj
```

## ⚙️ Konfiguracja

Każdy skrypt ma własny plik konfiguracyjny:

- `config.py` - konfiguracja dla `transcribe.py`
- `config_youtube_analyzer.py` - konfiguracja dla `youtube_analyzer.py`
- `config_convert_audio.py` - konfiguracja dla `convert_audio.py`
- `config_make_notes.py` - konfiguracja dla `make_notes.py`

Edytuj odpowiedni plik konfiguracyjny przed uruchomieniem skryptu.

## 🛠️ Narzędzia

### transcribe.py - Transkrypcja audio/wideo

Główne narzędzie do transkrypcji plików audio i wideo z obsługą:

- Transkrypcji pojedynczych plików
- Transkrypcji wielu plików z folderu
- Transkrypcji wideo YouTube
- Chunkingu długich nagrań
- Identyfikacji mówców
- Timestampów

#### Tryby pracy

**1. Transkrypcja pojedynczego pliku** (`MODE = "file"`)

```python
# W config_transcribe.py:
MODE = "file"
INPUT_FILE = "input/video/webscout_helion.mp4"
OUTPUT_FILE = "output/webscout_helion.txt"
```

```bash
python transcribe.py
```

**2. Transkrypcja wielu plików** (`MODE = "folder"`)

```python
# W config_transcribe.py:
MODE = "folder"
INPUT_FOLDER = "input/dss25"
OUTPUT_FOLDER = "output/dss25"
```

```bash
python transcribe.py
```

**3. Transkrypcja YouTube** (`MODE = "youtube"`)

```python
# W config_transcribe.py:
MODE = "youtube"
YOUTUBE_LINK = "https://youtu.be/xTCd8D8mQsk"
YOUTUBE_TITLE = "Paul Kingsnorth - The Spiritual Cost of the Digital Age"
```

```bash
python transcribe.py
```

#### Opcje konfiguracji

- `PROMPT_TYPE`: `"plain"` lub `"timestamps"` - typ transkrypcji
- `SPEAKERS`: Lista mówców (lub `None` dla automatycznej identyfikacji)
- `USE_CHUNKING`: `True`/`False` - czy dzielić długie nagrania na chunki
- `CHUNK_DURATION_MINUTES`: Długość chunka w minutach (domyślnie 8)

#### Przykłady

**Transkrypcja z timestampami i identyfikacją mówców:**

```python
PROMPT_TYPE = "timestamps"
SPEAKERS = ["Jan Kowalski", "Anna Nowak"]
USE_CHUNKING = True
CHUNK_DURATION_MINUTES = 30
```

**Transkrypcja prostego tekstu bez chunkingu:**

```python
PROMPT_TYPE = "plain"
SPEAKERS = None
USE_CHUNKING = False
```

---

### youtube_analyzer.py - Analiza wideo YouTube

Analizuje wideo YouTube bezpośrednio z URL, generując opis treści z timestampami.

#### Konfiguracja

```python
# W config_youtube_analyzer.py:
YOUTUBE_URL = "https://youtu.be/2w82OpqH73w"
OUTPUT_FILE = "output/youtube_analysis.txt"
MODEL_NAME = "gemini-2.0-flash"
```

#### Użycie

```bash
python youtube_analyzer.py
```

Skrypt:

1. Analizuje wideo YouTube
2. Generuje opis z timestampami co 30 sekund
3. Tworzy krótkie podsumowanie
4. Zapisuje wyniki do pliku

#### Funkcje

- Automatyczne wykrywanie czy wideo ma dźwięk
- Opis zarówno treści wizualnej jak i audio
- Timestamps co 30 sekund
- Generowanie podsumowania

---

### convert_audio.py - Konwersja formatów audio

Konwertuje pliki audio między formatami:

- MP4 → MP3 (ekstrakcja audio z wideo)
- AAC → MP3

#### Konfiguracja

```python
# W config_convert_audio.py:
INPUT_PATH = "input/video"  # Plik lub folder
OUTPUT_FOLDER = "input"
CONVERSION_TYPE = "mp4_to_mp3"  # "mp4_to_mp3", "aac_to_mp3", lub "auto"
MP3_BITRATE = "192k"  # "192k", "256k", "320k"
```

#### Tryby pracy

**1. Konwersja MP4 → MP3**

```python
CONVERSION_TYPE = "mp4_to_mp3"
INPUT_PATH = "input/video"  # Folder z plikami MP4
```

**2. Konwersja AAC → MP3**

```python
CONVERSION_TYPE = "aac_to_mp3"
INPUT_PATH = "input/aac"  # Folder z plikami AAC (rekurencyjnie)
```

**3. Automatyczne wykrywanie**

```python
CONVERSION_TYPE = "auto"
INPUT_PATH = "input"  # Automatycznie wykryje typ pliku
```

#### Użycie

```bash
python convert_audio.py
```

#### Funkcje

- Batch processing - konwersja wielu plików naraz
- Rekurencyjne przeszukiwanie folderów (dla AAC)
- Zachowanie struktury folderów
- Konfigurowalna jakość MP3 (bitrate)

---

### make_notes.py - Generowanie notatek

Generuje strukturyzowane notatki ze spotkań na podstawie transkrypcji.

#### Tryby pracy

**1. Pojedyncza transkrypcja** (`MODE = "single"`)

```python
# W config_make_notes.py:
MODE = "single"
INPUT_FILE = "output/transcript.txt"
OUTPUT_FILE = "output/notes/note.txt"
DESCRIPTION = "Spotkanie zespołu w dniu 10.12.2025"
```

```bash
python make_notes.py
```

Generuje notatkę zawierającą:

- Uczestników spotkania
- Przebieg rozmowy
- Najważniejsze wnioski
- Calls to action

**2. Batch processing** (`MODE = "many"`)

```python
# W config_make_notes.py:
MODE = "many"
TRANSCRIPTS_FOLDER = "output/dss25"
OUTPUT_FOLDER = "output/notes"
TRANSCRIPT_METADATA = {
    "transcript1.txt": {
        "author": "Jan Kowalski",
        "title": "Tytuł prezentacji",
        "description": "Opis z materiałów konferencyjnych"
    },
    # ...
}
```

```bash
python make_notes.py
```

Generuje dokument Word (.docx) z raportami dla wszystkich transkrypcji.

#### Funkcje

- Automatyczna identyfikacja uczestników
- Strukturyzowane notatki
- Batch processing z metadanymi
- Eksport do Word (.docx) dla wielu transkrypcji

---

## 📁 Struktura projektu

```
gemini-transcript/
├── config.py                    # Konfiguracja transcribe.py
├── config_youtube_analyzer.py   # Konfiguracja youtube_analyzer.py
├── config_convert_audio.py      # Konfiguracja convert_audio.py
├── config_make_notes.py         # Konfiguracja make_notes.py
├── transcribe.py                # Główny skrypt transkrypcji
├── youtube_analyzer.py          # Analiza wideo YouTube
├── convert_audio.py             # Konwersja formatów audio
├── make_notes.py                # Generowanie notatek
├── .env                         # Klucz API (nie commituj!)
├── input/                       # Pliki wejściowe
│   ├── video/                   # Pliki wideo
│   └── aac/                     # Pliki AAC
├── output/                      # Pliki wyjściowe
│   ├── chunks/                  # Chunki z długich nagrań
│   └── notes/                   # Wygenerowane notatki
└── README.md                    # Ta dokumentacja
```

## 💡 Przykłady użycia

### Przykład 1: Transkrypcja długiego nagrania z chunkingiem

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

### Przykład 2: Transkrypcja wielu plików z folderu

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

### Przykład 3: Pełny workflow - YouTube → Transkrypcja → Notatka

```bash
# 1. Transkrypcja YouTube
# config.py: MODE = "youtube"
python transcribe.py

# 2. Generowanie notatki
# config_make_notes.py: MODE = "single", INPUT_FILE = "output/youtube_transcript.txt"
python make_notes.py
```

### Przykład 4: Konwersja i transkrypcja

```bash
# 1. Konwersja MP4 → MP3
# config_convert_audio.py: CONVERSION_TYPE = "mp4_to_mp3"
python convert_audio.py

# 2. Transkrypcja skonwertowanych plików
# config.py: MODE = "folder"
python transcribe.py
```

## 🔍 Troubleshooting

### Problem: KeyError 'format' przy chunkingu

**Rozwiązanie:** Upewnij się, że plik audio jest poprawny i ffprobe może go odczytać. Sprawdź czy plik istnieje i czy ffmpeg jest zainstalowany.

### Problem: Błąd przy pobieraniu YouTube

**Rozwiązanie:** Upewnij się, że masz zainstalowany `pytubefix` i że link YouTube jest poprawny.

### Problem: Błąd przy konwersji audio

**Rozwiązanie:** 

- Dla MP4: upewnij się, że masz zainstalowany `moviepy`
- Dla AAC: upewnij się, że masz zainstalowany `pydub` i ffmpeg

### Problem: Brak modułu config_*

**Rozwiązanie:** Skrypty mają wbudowane domyślne wartości, ale zalecane jest utworzenie plików konfiguracyjnych dla lepszej kontroli.

## 📝 Uwagi

- Wszystkie skrypty wymagają klucza API Gemini w pliku `.env`
- Długie nagrania mogą wymagać chunkingu (domyślnie 8 minut)
- Transkrypcja YouTube automatycznie pobiera audio do folderu `input/`
- Pliki konfiguracyjne są opcjonalne - skrypty mają domyślne wartości

## 📄 Licencja

Ten projekt jest przeznaczony do użytku wewnętrznego.

## 🤝 Wsparcie

W razie problemów sprawdź:

1. Czy wszystkie zależności są zainstalowane
2. Czy plik `.env` zawiera poprawny klucz API
3. Czy pliki konfiguracyjne są poprawnie ustawione
4. Czy ffmpeg jest zainstalowany (dla chunkingu i konwersji)


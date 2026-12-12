"""
Audio Annotation Studio - Backend API

This module provides backend functionality for the Audio Annotation Studio.

It handles:
- Audio file uploads and YouTube audio imports.
- Audio conversion and preprocessing.
- Audio duration calculation and chunk generation.
- Data collection session creation.
- Sentence generation using the Gemini API.
- Sentence recording uploads and metadata storage.
- Audio information and download endpoints.

Framework: FastAPI
Audio Processing: FFmpeg
AI Integration: Google Gemini
"""
from __future__ import annotations
# Standard Python libraries
import json
import mimetypes
import re
import shutil
import subprocess
import uuid
import os
import time
import threading

# Environment configuration and AI integration
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Date, file paths, and type annotations
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Audio downloading and processing libraries
import imageio_ffmpeg
import yt_dlp

# FastAPI and request handling
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


# ============================================================
# DIRECTORIES AND CONFIGURATION
# ============================================================

# Get the absolute path of the backend directory.
BASE_DIR = Path(__file__).resolve().parent

# ============================================================
# GEMINI CONFIGURATION
# ============================================================

# Load environment variables from the backend .env file.
load_dotenv(BASE_DIR / ".env")

# Read Gemini API credentials and model configuration.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

# Initialize the Gemini client only when an API key is available.
gemini_client = (
    genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=60000)
    )
    if GEMINI_API_KEY
    else None
)

# Define directories used for audio storage and processing.
DATA_DIR = BASE_DIR / "data"

UPLOAD_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
CHUNK_DIR = DATA_DIR / "chunks"

# Directories used for speech data collection.
SPEECH_COLLECTION_DIR = DATA_DIR / "speech_collection"

GENERATED_SENTENCES_DIR = (
    SPEECH_COLLECTION_DIR / "generated_sentences"
)

RECORDINGS_DIR = SPEECH_COLLECTION_DIR / "recordings"

# Maximum duration of one audio chunk: 10 minutes.
CHUNK_SECONDS = 10 * 60

# Supported audio file extensions.
ALLOWED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".webm",
    ".opus",
}

# Create the required directories if they do not already exist.
for directory in (
    UPLOAD_DIR,
    PROCESSED_DIR,
    CHUNK_DIR,
    GENERATED_SENTENCES_DIR,
    RECORDINGS_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

# Initialize the FastAPI application.
app = FastAPI(
    title="Audio Annotation Studio API",
    version="1.1.0",
)

# Configure CORS to allow requests from the React frontend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# IN-MEMORY AUDIO REGISTRY
# ============================================================

# Stores metadata of uploaded and imported audio files.
# Audio IDs are used to retrieve the corresponding audio information.
AUDIO_ITEMS: dict[str, dict[str, Any]] = {}

# Stores the status and results of Gemini sentence-generation tasks.
GENERATION_TASKS: dict[str, dict[str, Any]] = {}

# Prevents simultaneous threads from modifying the task registry
# at the same time.
GENERATION_TASKS_LOCK = threading.Lock()


# ============================================================
# REQUEST MODELS
# ============================================================

class YouTubeRequest(BaseModel):
    """
    Request model for importing audio from YouTube.

    Attributes:
        url: URL of the YouTube video from which audio
             needs to be downloaded.
    """
    url: str


class DataCollectionRequest(BaseModel):
    """
    Request model for creating a speech data collection session.

    Attributes:
        domain: Category or domain of the sentences.
        description: Optional topic or additional description.
        language: Language in which sentences should be generated.
        sentence_count: Number of sentences requested.
                       Defaults to 20 when not provided.
    """
    domain: str = Field(min_length=1)
    description: str | None = None
    language: str = Field(min_length=1)
    sentence_count: int | None = Field(
        default=None,
        ge=1,
        le=500,
    )


class GenerateSentencesRequest(BaseModel):
    """
    Request model for starting sentence generation.

    Attributes:
        session_id: Unique identifier of the data collection session.
    """
    session_id: str = Field(min_length=1)

# ============================================================
# AUDIO HELPER FUNCTIONS
# ============================================================

def ffmpeg_executable() -> str:
    """
    Get the path of the FFmpeg executable.

    Returns:
        str: Path to the FFmpeg executable provided by imageio_ffmpeg.
    """
    return imageio_ffmpeg.get_ffmpeg_exe()

def read_duration(media_path: Path) -> float:
    """
    Calculate the duration of an audio or media file using FFmpeg.

    Args:
        media_path: Path to the media file.

    Returns:
        float: Duration of the media in seconds.

    Raises:
        RuntimeError: If FFmpeg cannot determine the media duration.
    """

    result = subprocess.run(
        [
            ffmpeg_executable(),
            "-hide_banner",
            "-i",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    output = (result.stderr or "") + (result.stdout or "")

    match = re.search(
        r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",
        output,
    )

    if not match:
        raise RuntimeError(
            "FFmpeg could not determine the media duration. "
            + output[-1200:]
        )

    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = float(match.group(3))

    return hours * 3600 + minutes * 60 + seconds


def prepare_audio(source_path: Path, audio_id: str) -> Path:
    """
    Convert the original audio into a standardized audio format.

    The processed audio is converted into mono, 16 kHz MP3 format
    to maintain a consistent format for audio processing.

    Args:
        source_path: Path to the original audio file.
        audio_id: Unique identifier assigned to the audio.

    Returns:
        Path: Path to the processed audio file.

    Raises:
        RuntimeError: If FFmpeg fails to convert the audio.
    """

    output_path = PROCESSED_DIR / f"{audio_id}_mono16k.mp3"

    command = [
        ffmpeg_executable(),
        "-y",
        "-i",
        str(source_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "64k",
        str(output_path),
    ]

    try:
        subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
        )

    except subprocess.CalledProcessError as exc:
        details = (exc.stderr or str(exc))[-2000:]

        raise RuntimeError(
            f"Audio conversion failed: {details}"
        ) from exc

    return output_path

def register_audio(
    source_path: Path,
    filename: str,
) -> dict[str, Any]:
    """
    Register an uploaded or imported audio file.

    Converts the source audio into the standard format, calculates
    its duration, determines the number of audio chunks, and stores
    its metadata in the in-memory audio registry.

    Args:
        source_path: Path to the original audio file.
        filename: Original name of the audio file.

    Returns:
        dict[str, Any]: Audio metadata excluding internal file paths.
    """

    audio_id = uuid.uuid4().hex

    processed_path = prepare_audio(
        source_path,
        audio_id,
    )

    duration = read_duration(processed_path)

    chunk_count = max(
        1,
        int((duration + CHUNK_SECONDS - 1) // CHUNK_SECONDS),
    )

    item = {
        "id": audio_id,
        "filename": filename,
        "duration": duration,
        "chunk_seconds": CHUNK_SECONDS,
        "chunk_count": chunk_count,
        "source_path": str(source_path),
        "processed_path": str(processed_path),
    }

    AUDIO_ITEMS[audio_id] = item

    return {
        key: value
        for key, value in item.items()
        if not key.endswith("_path")
    }

def get_audio_or_404(audio_id: str) -> dict[str, Any]:
    """
    Retrieve audio metadata using its unique audio ID.

    Args:
        audio_id: Unique identifier of the audio file.

    Returns:
        dict[str, Any]: Stored metadata of the requested audio.

    Raises:
        HTTPException: If the audio ID does not exist in the registry.
    """

    item = AUDIO_ITEMS.get(audio_id)

    if not item:
        raise HTTPException(
            status_code=404,
            detail=(
                "Audio session not found. "
                "Please upload or import the audio again."
            ),
        )

    return item


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health() -> dict[str, str]:
    """
    Check whether the Audio Annotation Studio backend is running.

    Returns:
        dict[str, str]: API status and service name.
    """

    return {
        "status": "ok",
        "service": "Audio Annotation Studio API",
    }

# ============================================================
# DATA COLLECTION: CREATE SESSION
# ============================================================

@app.post("/api/data-collection/session")
def create_data_collection_session(
    payload: DataCollectionRequest,
) -> dict[str, Any]:
    """
    Create a new speech data collection session.

    Receives the selected domain, language, optional description,
    and sentence count. Generates a unique session ID and saves
    the session configuration in a JSON file.

    Args:
        payload: Request containing data collection settings.

    Returns:
        dict[str, Any]: Success status, message, and session details.

    Raises:
        HTTPException: If required information is invalid or
                       the session JSON file cannot be saved.
    """

    domain = payload.domain.strip()
    language = payload.language.strip()
    description = (payload.description or "").strip()

    if not domain or not language:
        raise HTTPException(
            status_code=400,
            detail="Domain and language are required.",
        )

    session_id = uuid.uuid4().hex

    sentence_count = (
        payload.sentence_count
        if payload.sentence_count is not None
        else 20
    )

    session_data = {
        "session_id": session_id,
        "domain": domain,
        "description": description or None,
        "language": language,
        "sentence_count": sentence_count,
        "status": "configured",
        "sentences": [],
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    session_file = (
        GENERATED_SENTENCES_DIR / f"{session_id}.json"
    )

    try:
        with session_file.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                session_data,
                file,
                ensure_ascii=False,
                indent=4,
            )

    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not save data collection session.",
        ) from exc

    return {
        "success": True,
        "message": "Data collection session created.",
        "session": session_data,
    }
# ============================================================
# GEMINI BACKGROUND SENTENCE GENERATION
# ============================================================


def generate_sentences_background(
    task_id: str,
    session_id: str,
) -> None:
    """
    Generate speech sentences in the background using Google Gemini.

    Reads the data collection session configuration from its JSON file,
    creates a prompt based on the selected domain and language, and
    requests sentence generation from Gemini.

    After generation, it converts the response into structured
    sentence objects and saves them in the session JSON file.

    The generation task registry is updated with the task status,
    generated results, or error information.

    Args:
        task_id: Unique identifier of the background generation task.
        session_id: Unique identifier of the data collection session.

    Returns:
        None
    """
    session_file = (
        GENERATED_SENTENCES_DIR / f"{session_id}.json"
    )

    try:
        if gemini_client is None:
            raise RuntimeError(
                "Gemini API key is not configured."
            )

        with session_file.open("r", encoding="utf-8") as file:
            session_data = json.load(file)

        domain = session_data["domain"]
        description = session_data.get("description")
        language = session_data["language"]
        count = session_data["sentence_count"]

        prompt = f"""
Generate exactly {count} natural, meaningful sentences
in {language}.

Domain: {domain}
Topic: {description or domain}

Requirements:
1. Write all sentences in {language}.
2. Keep each sentence clear and suitable for speech recording.
3. Avoid duplicate sentences.
4. Use natural language, not translations from English.
5. Return only a numbered list of sentences.
6. Generate exactly {count} sentences.

Do not include an introduction or conclusion.
"""

        with GENERATION_TASKS_LOCK:
            GENERATION_TASKS[task_id]["status"] = "generating"

        # Start Gemini background generation
        task = gemini_client.interactions.create(
            model=GEMINI_MODEL,
            input=prompt,
            background=True,
        )

        # Poll until generation completes
        while True:
            task = gemini_client.interactions.get(task.id)

            if task.status == "completed":
                generated_text = task.output_text
                break

            if task.status == "failed":
                raise RuntimeError(str(task.error))

            time.sleep(5)

        # Convert Gemini output into individual sentences
        sentences = []

        for line in generated_text.splitlines():

            cleaned = re.sub(
                r"^\s*\d+[\.\)\-]\s*",
                "",
                line,
            ).strip()

            if cleaned:
                sentences.append(cleaned)

        if not sentences:
            raise RuntimeError(
                "Gemini returned no usable sentences."
            )

        # Create structured sentence objects
        structured_sentences = [
            {
                "id": index + 1,
                "text": sentence,
                "recording_status": "pending",
            }
            for index, sentence in enumerate(sentences)
        ]

        # Save generated data in session JSON
        session_data["generated_text"] = generated_text
        session_data["sentences"] = structured_sentences
        session_data["status"] = "generated"

        with session_file.open("w", encoding="utf-8") as file:
            json.dump(
                session_data,
                file,
                ensure_ascii=False,
                indent=4,
            )

        # Update task registry
        with GENERATION_TASKS_LOCK:
            GENERATION_TASKS[task_id]["status"] = "completed"
            GENERATION_TASKS[task_id]["result"] = structured_sentences

    except Exception as exc:

        with GENERATION_TASKS_LOCK:
            GENERATION_TASKS[task_id]["status"] = "failed"
            GENERATION_TASKS[task_id]["error"] = str(exc)


# ============================================================
# START AND CHECK SENTENCE GENERATION
# ============================================================
@app.post("/api/data-collection/generate")
def start_sentence_generation(
    payload: GenerateSentencesRequest,
) -> dict[str, Any]:
    """
    Start a background task for generating speech sentences.

    Validates the session ID, checks Gemini configuration,
    creates a unique task ID, and starts a background thread
    to generate sentences.

    Args:
        payload: Request containing the data collection session ID.

    Returns:
        dict[str, Any]: Success message, task ID, and initial status.

    Raises:
        HTTPException: If the session does not exist or the
                       Gemini API key is not configured.
    """
    session_id = payload.session_id.strip()

    session_file = (
        GENERATED_SENTENCES_DIR / f"{session_id}.json"
    )

    if not session_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Data collection session not found.",
        )

    if gemini_client is None:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is not configured.",
        )

    task_id = uuid.uuid4().hex

    with GENERATION_TASKS_LOCK:
        GENERATION_TASKS[task_id] = {
            "task_id": task_id,
            "session_id": session_id,
            "status": "queued",
        }

    worker = threading.Thread(
        target=generate_sentences_background,
        args=(task_id, session_id),
        daemon=True,
    )
    worker.start()

    return {
        "success": True,
        "message": "Sentence generation started.",
        "task_id": task_id,
        "status": "queued",
    }

@app.get("/api/data-collection/generation/{task_id}")
def get_generation_status(
    task_id: str,
) -> dict[str, Any]:
    """
    Retrieve the current status of a sentence-generation task.

    Uses a thread lock while accessing the generation task registry
    to ensure safe access to task information.

    Args:
        task_id: Unique identifier of the generation task.

    Returns:
        dict[str, Any]: Current task information and generation results.

    Raises:
        HTTPException: If the requested task ID does not exist.
    """
    with GENERATION_TASKS_LOCK:
        task = GENERATION_TASKS.get(task_id)

        if task is None:
            raise HTTPException(
                status_code=404,
                detail="Generation task not found.",
            )

        return task.copy()
    
# ============================================================
# DATA COLLECTION: SENTENCE RECORDING UPLOAD
# ============================================================


@app.post("/api/data-collection/recording/upload")
def upload_sentence_recording(
    session_id: str = Form(...),
    sentence_id: int = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """
    Upload and save an audio recording for a generated sentence.

    Validates the session ID, sentence ID, and audio file format.
    Saves the recording in the session-specific audio directory,
    calculates its duration, and updates the session JSON file.

    Recording metadata is also stored in a separate metadata JSON file.

    Args:
        session_id: Unique identifier of the data collection session.
        sentence_id: ID of the sentence being recorded.
        file: Uploaded audio recording.

    Returns:
        dict[str, Any]: Upload confirmation, recording ID,
                        sentence ID, and audio duration.

    Raises:
        HTTPException: If validation fails, the session or sentence
                       is not found, or the recording cannot be saved.
    """

    # Validate session ID
    if not re.fullmatch(r"[a-f0-9]{32}", session_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid session ID.",
        )

    # Validate sentence ID
    if sentence_id < 1:
        raise HTTPException(
            status_code=400,
            detail="Invalid sentence ID.",
        )

    # Validate audio extension
    original_name = Path(file.filename or "recording").name
    extension = Path(original_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format.",
        )

    # Find the collection session
    session_file = GENERATED_SENTENCES_DIR / f"{session_id}.json"

    if not session_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Data collection session not found.",
        )

    try:
        # Read session JSON
        with session_file.open("r", encoding="utf-8") as f:
            session_data = json.load(f)

        # Find requested sentence
        sentence = next(
            (
                item
                for item in session_data.get("sentences", [])
                if item.get("id") == sentence_id
            ),
            None,
        )

        if sentence is None:
            raise HTTPException(
                status_code=404,
                detail="Sentence not found in this session.",
            )

        # Create recording and audio directories
        session_recording_dir = RECORDINGS_DIR / session_id
        audio_dir = session_recording_dir / "audio"

        audio_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Generate unique audio filename
        audio_id = uuid.uuid4().hex
        saved_filename = (
            f"sentence_{sentence_id}_{audio_id}{extension}"
        )
        saved_path = audio_dir / saved_filename

        # Save uploaded audio
        with saved_path.open("wb") as destination:
            shutil.copyfileobj(file.file, destination)

        # Check that audio is not empty
        if saved_path.stat().st_size == 0:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=400,
                detail="Uploaded audio file is empty.",
            )

        # Calculate actual audio duration using FFmpeg
        duration = read_duration(saved_path)

        # Store recording information in session JSON
        sentence["recording_status"] = "recorded"
        sentence["recording"] = {
            "audio_id": audio_id,
            "filename": original_name,
            "saved_filename": saved_filename,
            "uploaded_at": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        # Save updated session JSON
        with session_file.open("w", encoding="utf-8") as f:
            json.dump(
                session_data,
                f,
                ensure_ascii=False,
                indent=4,
            )

        # Prepare metadata JSON
        metadata_file = session_recording_dir / "metadata.json"

        if metadata_file.is_file():
            with metadata_file.open("r", encoding="utf-8") as f:
                metadata = json.load(f)
        else:
            metadata = []

        # Add audio filepath, duration and sentence text
        metadata.append({
            "audio_filepath": f"audio/{saved_filename}",
            "duration": round(duration, 3),
            "text": sentence["text"],
        })

        # Save metadata JSON
        with metadata_file.open("w", encoding="utf-8") as f:
            json.dump(
                metadata,
                f,
                ensure_ascii=False,
                indent=4,
            )

        return {
            "success": True,
            "message": "Sentence recording uploaded successfully.",
            "session_id": session_id,
            "sentence_id": sentence_id,
            "audio_id": audio_id,
            "recording_status": "recorded",
            "duration": round(duration, 3),
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not save sentence recording: {exc}",
        ) from exc

# ============================================================
# AUDIO UPLOAD
# ============================================================

@app.post("/api/audio/upload")
def upload_audio(
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """
    Upload an audio file for annotation and processing.

    Validates the file extension, assigns a unique audio ID,
    saves the original audio file, and registers it for processing.

    Args:
        file: Audio file uploaded by the user.

    Returns:
        dict[str, Any]: Registered audio metadata.

    Raises:
        HTTPException: If the file format is unsupported or
                       the upload and processing operation fails.
    """

    original_name = Path(
        file.filename or "audio"
    ).name

    extension = Path(
        original_name
    ).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format.",
        )

    audio_id = uuid.uuid4().hex

    safe_source = UPLOAD_DIR / f"{audio_id}{extension}"

    try:
        with safe_source.open("wb") as destination:
            shutil.copyfileobj(
                file.file,
                destination,
            )

        return register_audio(
            safe_source,
            original_name,
        )

    except Exception as exc:
        safe_source.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc


# ============================================================
# YOUTUBE IMPORT
# ============================================================

@app.post("/api/youtube")
def import_youtube(
    payload: YouTubeRequest,
) -> dict[str, Any]:
    """
    Download and import audio from a YouTube video.

    Validates the YouTube URL, downloads the best available audio
    using yt-dlp, and registers the downloaded file for processing.

    Args:
        payload: Request containing the YouTube video URL.

    Returns:
        dict[str, Any]: Registered audio metadata.

    Raises:
        HTTPException: If the URL is invalid or the download
                       and audio registration process fails.
    """

    url = payload.url.strip()

    if not re.match(
        r"^https?://(www\.)?(youtube\.com|youtu\.be)/",
        url,
        re.IGNORECASE,
    ):
        raise HTTPException(
            status_code=400,
            detail="Enter a valid YouTube video URL.",
        )

    audio_id = uuid.uuid4().hex

    output_template = str(
        UPLOAD_DIR / f"{audio_id}.%(ext)s"
    )

    options = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(options) as downloader:

            info = downloader.extract_info(
                url,
                download=True,
            )

            downloaded_path = Path(
                downloader.prepare_filename(info)
            )

        if not downloaded_path.is_file():

            candidates = list(
                UPLOAD_DIR.glob(f"{audio_id}.*")
            )

            if not candidates:
                raise FileNotFoundError(
                    "yt-dlp did not produce a downloadable audio file."
                )

            downloaded_path = candidates[0]

        display_name = (
            f"{info.get('title') or 'youtube-audio'}"
            f"{downloaded_path.suffix}"
        )

        return register_audio(
            downloaded_path,
            display_name,
        )

    except Exception as exc:

        for candidate in UPLOAD_DIR.glob(
            f"{audio_id}.*"
        ):
            candidate.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail=f"YouTube import failed: {exc}",
        ) from exc


# ============================================================
# AUDIO INFORMATION
# ============================================================

@app.get("/api/audio/{audio_id}")
def audio_info(
    audio_id: str,
) -> dict[str, Any]:
    """
    Retrieve information about a registered audio file.

    Args:
        audio_id: Unique identifier of the audio file.

    Returns:
        dict[str, Any]: Audio metadata excluding internal file paths.

    Raises:
        HTTPException: If the audio ID is not found.
    """

    item = get_audio_or_404(audio_id)

    return {
        key: value
        for key, value in item.items()
        if not key.endswith("_path")
    }


# ============================================================
# DOWNLOAD ORIGINAL AUDIO
# ============================================================

@app.get("/api/audio/{audio_id}/download")
def download_audio(
    audio_id: str,
) -> FileResponse:
    """
    Download the original uploaded or imported audio file.

    Retrieves the audio metadata, verifies that the original
    file exists, and returns it as a downloadable response.

    Args:
        audio_id: Unique identifier of the audio file.

    Returns:
        FileResponse: Original audio file as a download.

    Raises:
        HTTPException: If the audio ID or original file is not found.
    """

    item = get_audio_or_404(audio_id)

    source_path = Path(
        item["source_path"]
    )

    if not source_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=(
                "The original audio file is no longer available. "
                "Please import it again."
            ),
        )

    download_name = Path(
        item.get("filename") or source_path.name
    ).name

    download_name = (
        download_name
        .replace("\r", "")
        .replace("\n", "")
        or source_path.name
    )

    media_type = (
        mimetypes.guess_type(download_name)[0]
        or "application/octet-stream"
    )

    return FileResponse(
        path=str(source_path),
        media_type=media_type,
        filename=download_name,
        headers={
            "Cache-Control": "no-store",
        },
    )


# ============================================================
# AUDIO CHUNK ENDPOINT
# ============================================================

@app.get("/api/audio/{audio_id}/chunk/{chunk_index}")
def audio_chunk(
    audio_id: str,
    chunk_index: int,
) -> FileResponse:
    """
    Retrieve a specific audio chunk for playback or annotation.

    Calculates the starting position and duration of the requested
    chunk. If the chunk has not already been generated, FFmpeg
    extracts it from the processed audio file and saves it.

    Args:
        audio_id: Unique identifier of the audio file.
        chunk_index: Zero-based index of the requested audio chunk.

    Returns:
        FileResponse: Requested audio chunk in MP3 format.

    Raises:
        HTTPException: If the audio is not found, the chunk index
                       is invalid, or FFmpeg fails to generate it.
    """

    item = get_audio_or_404(audio_id)

    if (
        chunk_index < 0
        or chunk_index >= item["chunk_count"]
    ):
        raise HTTPException(
            status_code=404,
            detail="Audio section not found.",
        )

    start = chunk_index * CHUNK_SECONDS

    duration = min(
        CHUNK_SECONDS,
        float(item["duration"]) - start,
    )

    chunk_path = CHUNK_DIR / (
        f"{audio_id}_chunk_{chunk_index + 1:03d}.mp3"
    )

    if (
        not chunk_path.is_file()
        or chunk_path.stat().st_size == 0
    ):

        command = [
            ffmpeg_executable(),
            "-y",
            "-ss",
            str(start),
            "-i",
            item["processed_path"],
            "-t",
            str(duration),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            str(chunk_path),
        ]

        try:
            subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=True,
            )

        except subprocess.CalledProcessError as exc:

            chunk_path.unlink(missing_ok=True)

            details = (exc.stderr or str(exc))[-1500:]

            raise HTTPException(
                status_code=500,
                detail=(
                    f"Could not prepare audio section: {details}"
                ),
            ) from exc

    return FileResponse(
        chunk_path,
        media_type="audio/mpeg",
        filename=chunk_path.name,
        headers={
            "Cache-Control": "public, max-age=3600",
        },
    )

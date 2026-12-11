# TARANG  — Audio Annotation Studio (React + FastAPI)

A React frontend and Python API adaptation of the supplied Streamlit annotation workflow.

## What is included

- YouTube URL import using `yt-dlp` on the Python backend.
- Download the original imported YouTube or uploaded audio from the active recording card (the original source, not the compressed waveform copy).
- Local audio upload (WAV, MP3, M4A, FLAC, OGG, WebM, OPUS).
- Backend FFmpeg conversion to mono, 16 kHz MP3 for waveform processing. The original source file is preserved.
- 10-minute waveform sections, generated on demand by the backend so long recordings do not need to be rendered as one large waveform.
- Drag-to-select waveform regions using WaveSurfer.js Regions plugin.
- Collapsible left navigation rail to give the editor more room.
- Wider waveform workspace with a taller waveform display and a compact annotation inspector.
- Annotation task selector with manual modes for speaker diarization, speaker-change marking, VAD (speech/non-speech), transcription, emotion, overlapping speech, and non-speech sound events.
- Task-specific annotation fields and JSON export that preserves the selected task and its labels.
- Speaker A–D labels, annotation list, search, deletion, and JSON export.
- Annotation timestamps are stored as seconds relative to the full recording, including selections made in later chunks.

## Requirements

- Python 3.10 or newer
- Node.js 20 or newer (Node 22 is fine)
- Internet access for YouTube imports

## 1. Start the backend (Python API)

Open a terminal in the `backend` folder:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

On Windows, if PowerShell blocks activation, either run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once in that terminal and activate again, or skip activation and use the Python interpreter where the requirements were installed.

The API health check is `http://localhost:8000/api/health`.

## 2. Start the React frontend

Open a **second** terminal in the `frontend` folder:

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally `http://localhost:5173`). Keep both terminals running while using the app.

## 3. Use the app

1. Import audio from a YouTube URL or choose a local file.
2. Wait for the backend to download/upload and convert the file.
3. Select a 10-minute section with the section selector or previous/next controls.
4. Drag across the waveform to select a segment.
5. Choose an **Annotation task**. For speaker diarization, choose Speaker A, B, C, or D. Other tasks expose their corresponding manual label or text fields.
6. Drag across the waveform to select a region, then click **Add annotation**.
7. Review or delete segments in the annotation table.
8. Export `annotations.json`.

For the default speaker-diarization task, the JSON retains `start`, `end`, and `speaker`. Other task modes add a `task` field and relevant task-specific values (for example `label`, `text`, `from_speaker`, `to_speaker`, or `speakers`). Example:

```json
{
  "audio_file": "example.m4a",
  "segments": [
    { "start": 631.25, "end": 639.8, "task": "speaker_diarization", "speaker": "Speaker A" }
  ]
}
```

`start` and `end` are seconds from the beginning of the complete recording, not from the beginning of the currently displayed chunk.

## Configuration

If the backend is not at `http://localhost:8000`, create `frontend/.env`:

```env
VITE_API_URL=http://your-backend-host:8000
```

Restart Vite after changing the environment variable.

## Important implementation notes

- This is a local-development starter, not a multi-user production service. The backend keeps its active audio registry in memory; restarting the API requires importing the audio again. Files are written under `backend/data/`.
- Annotation edits currently live in the browser session and are exported as JSON; they are not persisted to a server database.
- Speaker-change, VAD, transcription, emotion, overlap, and sound-event modes are manual annotation workflows. They do not run automatic speaker-change detection, speech recognition, or emotion-classification models.
- For production data collection, add authentication, project/dataset storage, persistent annotation APIs, audit history, and access controls.
- Only import/download recordings that you have the rights and permission to use.

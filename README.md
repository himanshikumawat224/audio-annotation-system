# TARANG – Audio Annotation Studio

A web-based audio annotation platform built using **React, FastAPI, and WaveSurfer.js**. TARANG provides an interface for importing audio, navigating waveforms, manually annotating speech segments, and exporting annotations in JSON format.

## Features

- Import audio using YouTube URLs.
- Upload local audio files (WAV, MP3, M4A, FLAC, OGG, WebM, OPUS).
- Convert audio to mono, 16 kHz MP3 for waveform processing while preserving the original source.
- Navigate long recordings using automatically generated 10-minute waveform sections.
- Select audio regions using WaveSurfer.js.
- Annotate speech using multiple annotation tasks:
  - Speaker diarization
  - Speaker-change marking
  - Voice Activity Detection (VAD)
  - Transcription
  - Emotion annotation
  - Overlapping speech
  - Non-speech sound events
- Assign Speaker A–D labels.
- Search, review, and delete annotations.
- Export annotations as JSON with timestamps relative to the complete recording.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, JavaScript, CSS |
| Backend | Python, FastAPI |
| Waveform visualization | WaveSurfer.js |
| Audio processing | FFmpeg |
| YouTube import | yt-dlp |
| Development server | Vite |

## Project Structure

```text
audio-annotation-system/
├── backend/
│   ├── api.py
│   ├── list_models.py
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── DataCollection.jsx
│   │   ├── main.jsx
│   │   └── styles.css
│   ├── package.json
│   └── index.html
├── .gitignore
├── README.md
├── run_backend.bat
└── run_frontend.bat
```

## Requirements

- Python 3.10 or newer
- Node.js 20 or newer
- Internet connection for YouTube imports
- FFmpeg

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/himanshikumawat224/audio-annotation-system.git
cd audio-annotation-system
```

### 2. Start the backend

Open a terminal:

```bash
cd backend
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Start FastAPI:

```bash
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Backend health check:

`http://localhost:8000/api/health`

### 3. Start the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL provided by Vite, normally:

`http://localhost:5173`

Keep both backend and frontend terminals running while using the application.

## How to Use

1. Import an audio recording using a YouTube URL or local upload.
2. Wait for the backend to process the audio.
3. Select a 10-minute waveform section.
4. Drag across the waveform to select a speech segment.
5. Choose the annotation task and relevant label.
6. Click **Add annotation**.
7. Review, search, or delete annotations.
8. Export the final annotations as `annotations.json`.

## Annotation Output

The exported JSON contains audio information and annotated segments.

Example:

```json
{
  "audio_file": "example.m4a",
  "segments": [
    {
      "start": 631.25,
      "end": 639.8,
      "task": "speaker_diarization",
      "speaker": "Speaker A"
    }
  ]
}
```

Timestamps are stored in seconds relative to the beginning of the complete recording.

## Current Implementation and Limitations

TARANG currently provides a **manual audio annotation workflow**. The speaker-change, VAD, transcription, emotion, overlap, and sound-event modes allow users to create annotations manually; they do not automatically run corresponding AI models.

Annotations are maintained in the browser session and exported as JSON. The backend maintains its active audio registry in memory, so audio must be imported again after restarting the API.

This project is currently a local-development starter rather than a multi-user production service.

## Future Scope

- User authentication and role-based access.
- Persistent project and annotation storage.
- Multi-user annotation workflows.
- Automatic speech recognition and speaker diarization integration.
- Dataset management and annotation review tools.
- Deployment for remote access.

## Author

**Audio Annotation Studio – TARANG**

Repository: https://github.com/himanshikumawat224/audio-annotation-system

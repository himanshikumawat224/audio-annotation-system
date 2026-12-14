# Audio Annotation Studio

A web-based audio data collection, processing, and manual annotation platform built using React, Python FastAPI, and WaveSurfer.js. The application supports audio importing, waveform navigation, manual speech annotation, sentence-based audio data collection, and structured JSON export.

## Features

### 1. Audio Import and Processing
- Import audio using YouTube URLs through `yt-dlp`.
- Upload local audio files (WAV, MP3, M4A, FLAC, OGG, WebM, OPUS).
- Download original imported or uploaded audio.
- Convert audio to mono, 16 kHz MP3 for waveform processing while preserving the original source.
- Divide long recordings into 10-minute waveform sections.
- Generate waveform sections on demand using the backend.

### 2. Audio Visualization
- Interactive waveform visualization using WaveSurfer.js.
- Drag-to-select audio regions.
- Navigate between different audio sections.
- Select specific audio segments for annotation.

### 3. Manual Annotation Modules

The application provides the following annotation tasks:

| Module | Purpose |
|---|---|
| Speaker Diarization | Assign speaker labels to speech segments. |
| Speaker Change Detection | Mark changes between active speakers. |
| Voice Activity Detection (VAD) | Label speech and non-speech regions. |
| Transcription | Enter spoken words corresponding to audio segments. |
| Emotion Annotation | Assign emotion labels to speech segments. |
| Overlapping Speech | Identify segments containing multiple simultaneous speakers. |
| Sound Event Detection | Label non-speech sounds and audio events. |

These are currently manual annotation workflows. They do not execute automatic machine learning inference.

### 4. Annotation Management
- Speaker labels from Speaker A to Speaker D.
- Task-specific annotation fields.
- Search, review, and delete annotations.
- Export annotations as structured JSON.
- Preserve timestamps relative to the complete recording, including annotations created in later audio sections.

### 5. Audio Data Collection
- Generate sentences using the configured Google Gemini API integration.
- Select language and domain for sentence generation.
- Record audio for individual sentences.
- Upload sentence recordings to the backend.
- Track sentence-generation progress.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, JavaScript, CSS |
| Backend | Python, FastAPI |
| Waveform Visualization | WaveSurfer.js |
| Audio Processing | Python, FFmpeg |
| YouTube Import | yt-dlp |
| Sentence Generation | Google Gemini API |
| Development Server | Vite |
| Data Export | JSON |
| Containerization | Docker, Docker Compose |

## Project Structure

```text
audio-annotation-system/
├── backend/
│   ├── api.py
│   ├── list_models.py
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── .dockerignore
│   └── data/
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── DataCollection.jsx
│   │   ├── main.jsx
│   │   └── styles.css
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── Dockerfile
│   └── .dockerignore
│
├── docker-compose.yml
├── .gitignore
├── README.md
├── run_backend.bat
└── run_frontend.bat
```

## Requirements

### Recommended: Docker Setup
- Docker Desktop
- Docker Compose (included with Docker Desktop)
- Internet connection for downloading images and using YouTube imports and Gemini API requests

### Alternative: Manual Setup
- Python 3.10 or newer
- Node.js 20 or newer
- npm
- FFmpeg support through the configured backend setup

## Installation and Setup

### Option 1: Run Using Docker (Recommended)

Docker Compose starts both the frontend and backend services together.

#### 1. Install Docker Desktop

Download and install Docker Desktop:

https://www.docker.com/products/docker-desktop/

Start Docker Desktop and ensure the Docker Engine is running.

Verify the installation:

```bash
docker --version
docker compose version
```

#### 2. Clone the Repository

```bash
git clone https://github.com/himanshikumawat224/audio-annotation-system.git
cd audio-annotation-system
```

#### 3. Configure Environment Variables

Create a `.env` file inside the `backend` directory:

```text
backend/.env
```

Add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Replace the example value with your actual API key.

Do not commit `.env` files or API keys to GitHub.

#### 4. Build and Start the Application

From the root project directory, run:

```bash
docker compose up -d --build
```

This command builds the frontend and backend images and starts both containers in the background.

#### 5. Access the Application

Once the containers are running, open:

| Service | URL |
|---|---|
| Frontend Application | http://localhost:5173 |
| Backend API | http://localhost:8000 |
| API Health Check | http://localhost:8000/api/health |
| Interactive API Documentation | http://localhost:8000/docs |

#### 6. Check Container Status

```bash
docker compose ps
```

To view application logs:

```bash
docker compose logs
```

To view backend logs:

```bash
docker compose logs backend
```

To view frontend logs:

```bash
docker compose logs frontend
```

#### 7. Stop the Application

```bash
docker compose down
```

This stops and removes the containers while preserving data stored in the mounted backend data directory.

To start the application again:

```bash
docker compose up -d
```

To rebuild the images after making code or dependency changes:

```bash
docker compose up -d --build
```

### Option 2: Manual Installation

Docker is not required when running the application manually.

#### 1. Clone the Repository

```bash
git clone https://github.com/himanshikumawat224/audio-annotation-system.git
cd audio-annotation-system
```

#### 2. Set Up the Backend

Open a terminal in the project directory:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a `.env` file inside the backend directory and configure the Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Start the FastAPI server:

```powershell
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

The backend runs at:

`http://localhost:8000`

API health check:

`http://localhost:8000/api/health`

Interactive API documentation:

`http://localhost:8000/docs`

If PowerShell blocks virtual environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

#### 3. Set Up the Frontend

Open a second terminal in the project directory:

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL provided by Vite, normally:

`http://localhost:5173`

Keep both backend and frontend terminals running while using the application.

## Application Workflow

1. Import an audio recording using a YouTube URL or local file upload.
2. Wait for the backend to process the audio.
3. Select a 10-minute audio section.
4. View the recording through the interactive waveform.
5. Drag across the waveform to select a segment.
6. Select the required annotation module.
7. Enter the relevant speaker label, transcription, emotion, or other task-specific information.
8. Add the annotation.
9. Review, search, or delete annotations.
10. Export the completed annotation data as a JSON file.

## Annotation Data Format

Annotations are exported in JSON format.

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

### Timestamp Convention

- `start`: Beginning of the annotated segment in seconds.
- `end`: Ending of the annotated segment in seconds.
- `task`: Annotation task selected by the user.
- Additional fields store task-specific information.

All timestamps are relative to the beginning of the complete recording, not the currently displayed audio section.

## Configuration

### Backend Configuration

The backend uses environment variables for configuration, including the Gemini API key.

Create `backend/.env`:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Do not commit API keys or other secrets to GitHub.

### Frontend Configuration

If the backend is running on a different host or port, configure the frontend API URL.

Create a `.env` file inside the frontend directory:

```env
VITE_API_URL=http://your-backend-host:8000
```

Restart the Vite development server after changing the environment variable.

For Docker Compose, the frontend service is configured to access the backend through `http://localhost:8000` from the browser.

## Docker Configuration

The project uses separate Dockerfiles for the frontend and backend.

- **Backend Dockerfile:** Uses Python 3.11, installs backend dependencies and FFmpeg, and starts the FastAPI application using Uvicorn.
- **Frontend Dockerfile:** Uses Node.js 20 Alpine, installs npm dependencies, and starts the Vite development server.
- **Docker Compose:** Builds and runs both services, maps their ports, loads backend environment variables, and mounts the backend data directory.

The backend data directory is mounted from the host into the backend container so that generated and processed files can persist when containers are recreated.

## Current Implementation and Limitations

- The application is currently designed as a local-development system.
- The backend maintains its active audio registry in memory. Restarting the API requires importing the audio again.
- Processed audio files are stored under `backend/data/`.
- Annotation edits are maintained in browser-session state and exported as JSON.
- Annotation data is not yet persisted in a server-side database.
- Speaker diarization, speaker-change detection, VAD, transcription, emotion, overlap, and sound-event annotation are manual workflows.
- The application does not currently train or run automatic machine learning models for these annotation tasks.
- The current setup is not configured as a multi-user production service.

## Future Scope

- Integration of automatic speaker diarization models.
- Machine learning-based voice activity detection.
- Automatic speech recognition and transcription.
- Emotion recognition and overlapping speech detection.
- Sound event classification.
- Model training and fine-tuning using collected and annotated audio datasets.
- Database integration for persistent storage.
- User authentication and role-based access control.
- Cloud deployment and dataset management.
- Annotation history and audit tracking.

## Responsible Data Usage

Only import, download, record, and annotate audio for which you have the necessary rights and permissions.

## Repository

[Audio Annotation Studio on GitHub](https://github.com/himanshikumawat224/audio-annotation-system)

from pathlib import Path
from datetime import datetime, timezone
import json
import os
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
from math import gcd

PROJECT_DIR = Path(__file__).resolve().parent
JSON_DIR = PROJECT_DIR / "outputs" / "json"
JSON_DIR.mkdir(parents=True, exist_ok=True)

# Set DIARIZATION_AUDIO_PATH to your recording's absolute path before running.
# The default points to a local data/ folder inside the project.
# Uploaded audio directory
UPLOADED_AUDIO_DIR = PROJECT_DIR / "data" / "uploaded"

# Fallback for existing AMI experiments
DEFAULT_AUDIO_PATH = PROJECT_DIR / "data" / "ES2006d.Mix-Headset.wav"

SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm", ".aac"
}
DEFAULT_FINETUNED_MODEL_PATH = PROJECT_DIR / "models" / "ami_es2006d_silero_finetuned.jit"
SPEAKER_MODEL_DIR = PROJECT_DIR / "models" / "speechbrain_ecapa_model"

def get_audio_path():
    """
    Select the audio recording for all task scripts.

    Priority:
    1. Explicit DIARIZATION_AUDIO_PATH environment variable.
    2. A single audio file in data/uploaded/.
    3. Existing AMI fallback, if available.

    If multiple uploaded recordings exist, require an explicit selection.
    """
    configured_path = os.environ.get("DIARIZATION_AUDIO_PATH", "").strip()

    if configured_path:
        path = Path(configured_path).expanduser()

        if not path.is_file():
            raise FileNotFoundError(f"Configured audio file not found: {path}")

        if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            raise ValueError(f"Unsupported audio format: {path.suffix}")

        return path

    if UPLOADED_AUDIO_DIR.exists():
        uploaded_files = sorted(
            path for path in UPLOADED_AUDIO_DIR.iterdir()
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
        )

        if len(uploaded_files) == 1:
            return uploaded_files[0]

        if len(uploaded_files) > 1:
            filenames = "\n".join(f" - {path.name}" for path in uploaded_files)
            raise RuntimeError(
                "Multiple uploaded audio files found. "
                "Set DIARIZATION_AUDIO_PATH to select one:\n"
                + filenames
            )

    if DEFAULT_AUDIO_PATH.is_file():
        return DEFAULT_AUDIO_PATH

    raise FileNotFoundError(
        "No audio file found. Upload one recording to "
        f"{UPLOADED_AUDIO_DIR}, or set DIARIZATION_AUDIO_PATH."
    )

def get_finetuned_model_path():
    """Return the configured fine-tuned Silero checkpoint path."""
    return Path(os.environ.get("SILERO_VAD_MODEL_PATH", str(DEFAULT_FINETUNED_MODEL_PATH))).expanduser()

def get_speaker_model_dir():
    """Local cache directory for SpeechBrain's ECAPA-TDNN model."""
    return Path(os.environ.get("SPEAKER_MODEL_DIR", str(SPEAKER_MODEL_DIR))).expanduser()

def get_dataset_name():
    """Dataset label is optional; never assume every recording is AMI."""
    value = os.environ.get("DIARIZATION_DATASET", "").strip()
    return value or None

def get_target_sample_rate():
    rate = int(os.environ.get("DIARIZATION_SAMPLE_RATE", "16000"))
    if rate <= 0:
        raise ValueError("DIARIZATION_SAMPLE_RATE must be a positive integer.")
    return rate

def get_num_speakers():
    """Return a known speaker count, or None to request automatic clustering."""
    raw = os.environ.get("DIARIZATION_NUM_SPEAKERS", "").strip()
    if not raw or raw.lower() in {"auto", "none", "unknown"}:
        return None
    count = int(raw)
    if count < 2:
        raise ValueError("DIARIZATION_NUM_SPEAKERS must be >= 2, or set to 'auto'.")
    return count


def load_audio_mono(audio_path, target_sample_rate=None):
    """
    Load audio as mono and optionally resample it.

    Supports formats readable by soundfile.
    Uses ffmpeg as a fallback for formats such as WebM.
    """
    import subprocess

    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        audio, sample_rate = sf.read(audio_path, dtype="float32")

    except Exception:
        # Fallback for formats not supported by soundfile
        command = [
            "ffmpeg",
            "-v", "error",
            "-i", str(audio_path),
            "-f", "f32le",
            "-ac", "1",
            "-ar", str(target_sample_rate or 16000),
            "-"
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            check=True
        )

        audio = np.frombuffer(result.stdout, dtype=np.float32)
        sample_rate = target_sample_rate or 16000

    # Convert stereo/multichannel audio to mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Resample if requested
    if target_sample_rate is not None and sample_rate != target_sample_rate:
        common_divisor = gcd(int(sample_rate), int(target_sample_rate))

        audio = resample_poly(
            audio,
            target_sample_rate // common_divisor,
            sample_rate // common_divisor
        )

        sample_rate = target_sample_rate

    return audio.astype(np.float32), int(sample_rate)


def find_task_json(task_name, recording_id):
    path = JSON_DIR / f"{recording_id}_{task_name}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}. Run the previous pipeline stage first."
        )
    return path


def get_audio_metadata(audio_path, dataset=None):
    import soundfile as sf
    import subprocess
    import json
    from pathlib import Path

    audio_path = str(audio_path)

    try:
        # Read metadata using SoundFile
        info = sf.info(audio_path)
        duration = info.duration
        sample_rate = info.samplerate
        channels = info.channels
        num_samples = info.frames

    except Exception:
        # Use FFprobe for formats such as WebM
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries",
                "format=duration:stream=sample_rate,channels",
                "-of", "json",
                audio_path
            ],
            capture_output=True,
            text=True,
            check=True
        )

        probe = json.loads(result.stdout)
        duration = float(probe["format"]["duration"])

        audio_stream = next(
            stream for stream in probe["streams"]
            if "sample_rate" in stream
        )

        sample_rate = int(audio_stream["sample_rate"])
        channels = int(audio_stream["channels"])
        num_samples = int(duration * sample_rate)

    return {
        "recording_id": Path(audio_path).stem,
        "audio_file": str(Path(audio_path).resolve()),
        "duration_sec": duration,
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "num_samples": num_samples,
        "dataset": dataset
    }


def save_task_json(task_name, audio_metadata, predictions,
                   ground_truth=None, evaluation=None, metadata=None):
    result = {
        "schema_version": "1.0",
        "task": task_name,
        "audio": audio_metadata,
        "ground_truth": ground_truth,
        "predictions": predictions,
        "evaluation": evaluation,
        "metadata": metadata or {},
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    output_path = JSON_DIR / f"{audio_metadata['recording_id']}_{task_name}.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    print("JSON saved to:", output_path)
    return output_path


"""
PURPOSE:
Extract basic numerical features and audio metadata from a recording.

WHAT THIS CODE DOES:
1. Loads the audio file.
2. Calculates its duration, sample rate, and number of samples.
3. Calculates RMS energy and peak amplitude.
4. Saves the extracted features and recording metadata to JSON.

NOTE:
These are basic signal-level features, not speaker embeddings.
This script does not detect speech, identify speakers, or train a model.
"""

import sys
from pathlib import Path
from importlib import import_module

import numpy as np
import soundfile as sf

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

common = import_module("common")


def extract_features(audio_path):
    audio, sample_rate = common.load_audio_mono(audio_path)

    audio = audio.astype(np.float64)

    if len(audio) == 0:
        raise ValueError("The audio file is empty.")

    duration_sec = len(audio) / sample_rate
    rms_energy = float(np.sqrt(np.mean(audio ** 2)))
    peak_amplitude = float(np.max(np.abs(audio)))

    return {
        "duration_sec": round(float(duration_sec), 3),
        "sample_rate_hz": int(sample_rate),
        "num_samples": int(len(audio)),
        "rms_energy": round(rms_energy, 6),
        "peak_amplitude": round(peak_amplitude, 6)
    }



if __name__ == "__main__":

    print("\n=== Task 01: Feature Extraction ===")

    # Ask for audio path
    audio_input = input("Enter audio file path: ").strip().strip('"').strip("'")
    audio_path = Path(audio_input).expanduser()

    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Ask for annotation JSON path
    json_input = input("Enter annotation JSON path: ").strip().strip('"').strip("'")
    json_path = Path(json_input).expanduser()

    if not json_path.is_file():
        raise FileNotFoundError(f"Annotation JSON not found: {json_path}")

    # Load annotation JSON
    import json

    with open(json_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    # Extract audio features
    features = extract_features(str(audio_path))

    # Get audio metadata
    audio_metadata = common.get_audio_metadata(
        str(audio_path),
        dataset=common.get_dataset_name()
    )

    # Save feature extraction output
    output_path = common.save_task_json(
        task_name="feature_extraction",
        audio_metadata=audio_metadata,
        predictions=features,
        metadata={
            "annotation_json_path": str(json_path.resolve()),
            "annotation_segments": len(annotations.get("segments", [])),
            "features": [
                "duration_sec",
                "sample_rate_hz",
                "num_samples",
                "rms_energy",
                "peak_amplitude"
            ]
        }
    )

    print("\nFeature extraction completed.")
    print("Extracted features:", features)
    print("Saved output:", output_path)

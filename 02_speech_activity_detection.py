
"""
PURPOSE:
Detect speech regions in an audio recording using the pretrained
Silero Voice Activity Detection (VAD) model.

WHAT THIS CODE DOES:
1. Loads the audio recording.
2. Uses Silero VAD to identify speech start and end times.
3. Labels each detected region as "Speech".
4. Saves the predictions and audio metadata as a JSON file
   using the shared functions in common.py.

OUTPUT:
A JSON file containing the detected speech regions and their
start and end timestamps.

NOTE:
This script uses a pretrained Silero VAD model. It does not
fine-tune or train the model.
"""

import sys
from pathlib import Path
from importlib import import_module

# Make the project folder available for importing shared functions.
PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from silero_vad import load_silero_vad, get_speech_timestamps, read_audio

# Import shared JSON-saving and metadata functions.
common = import_module("common")

# Path to the input audio recording.
audio_path = common.get_audio_path()

if not audio_path.exists():
    raise FileNotFoundError(f"Audio file not found: {audio_path}")

# Load audio at 16 kHz, as expected by this VAD workflow.
audio_array, _ = common.load_audio_mono(audio_path, target_sample_rate=16000)
import torch
audio = torch.from_numpy(audio_array)

# Prefer the fine-tuned checkpoint bundled/configured for this project.
fine_tuned_path = common.get_finetuned_model_path()

if fine_tuned_path.exists():
    import torch
    model = torch.jit.load(str(fine_tuned_path), map_location="cpu")
    model.eval()
    model_name = "Fine-tuned Silero VAD"
    training_mode = "fine-tuned decoder inference"
else:
    allow_fallback = __import__("os").environ.get("ALLOW_PRETRAINED_VAD_FALLBACK", "false").lower() in {"1", "true", "yes"}
    if not allow_fallback:
        raise FileNotFoundError(
            f"Fine-tuned Silero checkpoint not found: {fine_tuned_path}. "
            "Set SILERO_VAD_MODEL_PATH to the checkpoint, or explicitly set "
            "ALLOW_PRETRAINED_VAD_FALLBACK=true to use pretrained Silero instead."
        )
    print(f"WARNING: checkpoint missing ({fine_tuned_path}); using pretrained Silero because fallback was explicitly enabled.")
    model = load_silero_vad(onnx=False)
    model_name = "Silero VAD (pretrained fallback)"
    training_mode = "pretrained inference; fine-tuned checkpoint unavailable"

# Detect speech regions and return timestamps in seconds.
speech_regions = get_speech_timestamps(
    audio,
    model,
    threshold=0.6,
    sampling_rate=16000,
    return_seconds=True
)

# Convert predictions into a consistent, JSON-friendly format.
predictions = [
    {
        "start_sec": round(float(region["start"]), 3),
        "end_sec": round(float(region["end"]), 3),
        "label": "Speech"
    }
    for region in speech_regions
]

# Gather information about the recording.
audio_metadata = common.get_audio_metadata(
    str(audio_path),
    dataset=common.get_dataset_name()
)

# Save predictions through the project's shared JSON function.
output_path = common.save_task_json(
    task_name="speech_activity_detection",
    audio_metadata=audio_metadata,
    predictions=predictions,
    metadata={
        "model": model_name,
        "sample_rate_hz": 16000,
        "training_mode": training_mode
    }
)

print("Speech activity detection completed.")
print("Number of detected speech regions:", len(predictions))
print("First 5 predictions:")
print(predictions[:5])
print("Saved output:", output_path)

"""
PURPOSE:
Detect speaker changes in any recording with a fine-tuned WavLM classifier.

WHAT THIS CODE DOES:
1. Loads the audio and the fine-tuned checkpoint.
2. Slides a 2-second window across the WHOLE recording and computes a
   change probability for every window position.
3. Decodes that probability curve into discrete change events:
   local peaks above the threshold, with non-maximum suppression.
   (The old code kept the first window above the threshold, which sat on the
   leading edge of a high-probability stretch, often ~1 s before the change,
   and repeated every second inside long stretches.)
4. Saves the events, the full probability curve and all settings as JSON.

Threshold, window step, minimum spacing between events and the model head
are read from the checkpoint written by finetune_speaker_change.py, so
inference always uses what training selected. Optional overrides:

    SPEAKER_CHANGE_CHECKPOINT    path to a checkpoint
    SPEAKER_CHANGE_THRESHOLD     probability threshold
    SPEAKER_CHANGE_STEP_SEC      window hop
    SPEAKER_CHANGE_MIN_GAP_SEC   minimum spacing between two events

Note: the model only has meaning inside the audio it can judge. Changes in
the first/last second cannot be detected (a window needs 1 s on each side),
and if only part of a recording was annotated, evaluate only that part.
"""

import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

common = import_module("common")
core = import_module("speaker_change_core")


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

CHECKPOINT_PATH = Path(
    os.environ.get(
        "SPEAKER_CHANGE_CHECKPOINT",
        PROJECT_DIR / "wavlm_frontend_training_outputs" / "best_wavlm_speaker_change.pt",
    )
)

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(f"Fine-tuned WavLM checkpoint not found: {CHECKPOINT_PATH}")


def env_float(name):
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else None


# ------------------------------------------------------------
# 2. Device
# ------------------------------------------------------------

if torch.cuda.is_available():
    device = torch.device("cuda")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Running on:", device)


# ------------------------------------------------------------
# 3. Load model + settings from the checkpoint
# ------------------------------------------------------------

print("Loading fine-tuned checkpoint...")

model, config = core.load_checkpoint(CHECKPOINT_PATH, device)
extractor = core.load_extractor(config.get("model_name", core.MODEL_NAME))

STEP_SEC = env_float("SPEAKER_CHANGE_STEP_SEC") or float(
    config.get("step_sec", core.DEFAULT_STEP_SEC))

MIN_CHANGE_GAP_SEC = env_float("SPEAKER_CHANGE_MIN_GAP_SEC")
if MIN_CHANGE_GAP_SEC is None:
    MIN_CHANGE_GAP_SEC = float(config.get("min_distance_sec", 1.0))

PROBABILITY_THRESHOLD = env_float("SPEAKER_CHANGE_THRESHOLD")
threshold_source = "environment override"
if PROBABILITY_THRESHOLD is None:
    PROBABILITY_THRESHOLD = config.get("threshold")
    threshold_source = "checkpoint"
    if PROBABILITY_THRESHOLD is None:
        PROBABILITY_THRESHOLD = 0.5
        threshold_source = "default (legacy checkpoint has no tuned threshold)"
        print("WARNING: legacy checkpoint - no tuned threshold stored. Using 0.5. "
              "Retrain with the new finetune_speaker_change.py for a tuned one.")
    elif not config.get("threshold_tuned", True):
        print("WARNING: the checkpoint's threshold was not tuned on held-out "
              "data (training found no usable threshold).")

PROBABILITY_THRESHOLD = float(PROBABILITY_THRESHOLD)

if STEP_SEC <= 0:
    raise ValueError("STEP_SEC must be greater than zero.")
if not 0 <= PROBABILITY_THRESHOLD <= 1:
    raise ValueError("Probability threshold must be between 0 and 1.")
if MIN_CHANGE_GAP_SEC < 0:
    raise ValueError("Minimum change gap cannot be negative.")

print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"Head: {config.get('head')} | threshold {PROBABILITY_THRESHOLD:.3f} "
      f"({threshold_source}) | step {STEP_SEC}s | min spacing {MIN_CHANGE_GAP_SEC}s")


# ------------------------------------------------------------
# 4. Load audio
# ------------------------------------------------------------

audio_path = common.get_audio_path()

if not audio_path.exists():
    raise FileNotFoundError(f"Audio file not found: {audio_path}")

audio, sample_rate = common.load_audio_mono(
    audio_path, target_sample_rate=core.SAMPLE_RATE)

if sample_rate != core.SAMPLE_RATE:
    raise ValueError(f"Expected {core.SAMPLE_RATE} Hz audio, got {sample_rate} Hz.")

audio = np.asarray(audio, dtype=np.float32).reshape(-1)
duration = len(audio) / sample_rate

print("Audio:", audio_path)
print("Audio duration:", round(duration, 2), "seconds")

if duration < core.WINDOW_SEC:
    raise ValueError("Audio must contain at least one complete 2-second window.")


# ------------------------------------------------------------
# 5. Probability curve over the whole recording
# ------------------------------------------------------------

print("Running speaker-change detection...")

starts = core.window_starts(duration, STEP_SEC)
probabilities = core.predict_probabilities(model, extractor, audio, starts, device)

window_count = len(starts)


# ------------------------------------------------------------
# 6. Decode the curve into change events
# ------------------------------------------------------------

events = core.decode_events(
    starts, probabilities, PROBABILITY_THRESHOLD, MIN_CHANGE_GAP_SEC)

predictions = []

for e in events:
    start_sec = float(starts[e["window_index"]])
    predictions.append({
        "time_sec": round(e["time_sec"], 3),
        "label": "Possible speaker change",
        "change_probability": round(e["change_probability"], 4),
        "window_start_sec": round(start_sec, 3),
        "window_end_sec": round(start_sec + core.WINDOW_SEC, 3),
    })


# ------------------------------------------------------------
# 7. Recording metadata and JSON output
# ------------------------------------------------------------

audio_metadata = common.get_audio_metadata(
    str(audio_path), dataset=common.get_dataset_name())

output_path = common.save_task_json(
    task_name="speaker_change_detection",
    audio_metadata=audio_metadata,
    predictions=predictions,
    metadata={
        "model": "Fine-tuned WavLM Base Plus",
        "base_model": config.get("model_name", core.MODEL_NAME),
        "checkpoint": str(CHECKPOINT_PATH),
        "method": "fine-tuned binary speaker-change classification, peak-decoded",
        "head": config.get("head"),
        "sample_rate_hz": core.SAMPLE_RATE,
        "window_sec": core.WINDOW_SEC,
        "step_sec": STEP_SEC,
        "probability_threshold": PROBABILITY_THRESHOLD,
        "threshold_source": threshold_source,
        "minimum_change_gap_sec": MIN_CHANGE_GAP_SEC,
        "windows_processed": window_count,
        "labels": ["No-change", "Change"],
        "probability_curve": {
            "first_center_sec": float(starts[0] + core.WINDOW_SEC / 2),
            "step_sec": STEP_SEC,
            "probabilities": [round(float(p), 4) for p in probabilities],
        },
    },
)


# ------------------------------------------------------------
# 8. Display results
# ------------------------------------------------------------

print("\nSpeaker change detection completed.")
print("Windows processed:", window_count)
print("Change events:", len(predictions))
print("\nFirst 5 predictions:")
print(predictions[:5])
print("\nSaved output:", output_path)


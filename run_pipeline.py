"""Run all five diarization stages in dependency order."""
import os
import runpy
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# Optional environment defaults; user can set these before running.

stages = [
    "01_feature_extraction.py",
    "02_speech_activity_detection.py",
    "03_speaker_change_detection.py",
    "04_speech_turn_representation.py",
    "05_speech_turn_clustering.py",
]

# Validate the recording path once before starting expensive model downloads.
import common
print("Recording:", common.get_audio_path())
print("Dataset:", common.get_dataset_name())
print("Requested speakers:", common.get_num_speakers() or "automatic / unknown (clustering stage must support this)")

for stage in stages:
    print(f"\n{'=' * 16} {stage} {'=' * 16}")
    runpy.run_path(str(PROJECT_DIR / stage), run_name="__main__")

print("\nAll five stages completed. Outputs are in outputs/json/.")

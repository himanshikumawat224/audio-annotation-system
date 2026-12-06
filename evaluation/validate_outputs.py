"""Validate JSON files emitted by the five-stage pipeline."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common

required = {"schema_version", "task", "audio", "ground_truth", "predictions", "evaluation", "metadata", "created_at"}
tasks = ["feature_extraction", "speech_activity_detection", "speaker_change_detection", "speech_turn_representation", "speech_turn_clustering"]
recording_id = common.get_audio_path().stem
failed = False
for task in tasks:
    path = common.find_task_json(task, recording_id)
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    missing = required - set(data)
    if missing:
        failed = True
        print(f"FAIL {path.name}: missing keys {sorted(missing)}")
        continue
    if data["task"] != task or data["audio"].get("recording_id") != recording_id:
        failed = True
        print(f"FAIL {path.name}: task/recording ID mismatch")
        continue
    if data["predictions"] is None:
        failed = True
        print(f"FAIL {path.name}: predictions is null")
        continue
    print(f"OK {path.name}: valid JSON; prediction type={type(data['predictions']).__name__}")
if failed:
    raise SystemExit("Output validation failed.")
print("All five task JSON files passed structural validation.")

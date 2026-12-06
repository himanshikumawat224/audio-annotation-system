"""
PURPOSE:
Represent each detected speech turn using a numerical speaker embedding.

WHAT THIS CODE DOES:
1. Loads the audio recording.
2. Reads speech-turn timestamps from the previous stages.
3. Extracts each speech turn from the recording.
4. Loads the pretrained ECAPA-TDNN architecture with fine-tuned
   embedding weights.
5. Generates a speaker embedding for each approximate turn.
6. Saves embeddings and timestamps as JSON.

NOTE:
An embedding is a numerical vector, not a speaker name or ID.
The embedding network was fine-tuned using AMI speaker labels.
Speaker IDs are assigned later by the clustering stage.
"""

import sys
import json
from pathlib import Path
from importlib import import_module

import numpy as np
import soundfile as sf
import torch
import torch._dynamo

from speechbrain.inference.speaker import EncoderClassifier

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

common = import_module("common")

audio_path = common.get_audio_path()

if not audio_path.exists():
    raise FileNotFoundError(f"Audio file not found: {audio_path}")

# Load the recording.
audio, sample_rate = common.load_audio_mono(
    audio_path, target_sample_rate=common.get_target_sample_rate()
)

# Locate the JSON produced by speaker-change detection.
input_path = common.find_task_json(
    "speaker_change_detection", audio_path.stem
)
with input_path.open("r", encoding="utf-8") as file:
    change_data = json.load(file)

# Use VAD speech regions as the outer boundaries. Speaker-change points
# only split speech regions; they must not turn silence into speech turns.
vad_path = common.find_task_json("speech_activity_detection", audio_path.stem)
with vad_path.open("r", encoding="utf-8") as file:
    vad_data = json.load(file)
speech_regions = [
    (float(item["start_sec"]), float(item["end_sec"]))
    for item in vad_data["predictions"]
    if item.get("label") == "Speech"
    and item.get("start_sec") is not None
    and item.get("end_sec") is not None
    and float(item["end_sec"]) > float(item["start_sec"])
]
change_points = [float(point["time_sec"]) for point in change_data["predictions"]
                 if point.get("time_sec") is not None]

# Split each VAD region at candidate change points that fall strictly inside it.
turn_intervals = []
for speech_start, speech_end in speech_regions:
    splits = sorted(t for t in change_points if speech_start < t < speech_end)
    edges = [speech_start, *splits, speech_end]
    turn_intervals.extend(zip(edges[:-1], edges[1:]))

# Load the pretrained speaker embedding model.
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", device)

model = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir=str(common.get_speaker_model_dir()),
    run_opts={"device": device}
)
# Load the fine-tuned ECAPA embedding weights.
checkpoint_path = (
    PROJECT_DIR
    / "ecapa_frontend_training_outputs"
    / "best_ecapa_frontend_finetuned.pt"
)

# Load the fine-tuned checkpoint.
if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"Fine-tuned ECAPA checkpoint not found: {checkpoint_path}"
    )

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False
)

# Load the fine-tuned embedding network weights.
model.mods.embedding_model.load_state_dict(
    checkpoint["embedding_model_state_dict"],
    strict=True
)

model.eval()

print("Fine-tuned ECAPA checkpoint loaded:", checkpoint_path)
print("Loaded fine-tuned ECAPA embedding model.")

predictions = []

# Extract one embedding per approximate turn.
for start_sec, end_sec in turn_intervals:
    start_sample = int(start_sec * sample_rate)
    end_sample = int(end_sec * sample_rate)

    segment = audio[start_sample:end_sample]

    # Skip very short segments that are unsuitable for embedding extraction.
    if len(segment) < int(0.5 * sample_rate):
        continue

    waveform = torch.tensor(segment, dtype=torch.float32).unsqueeze(0)
    waveform = waveform.to(device)

    with torch.no_grad():
        embedding = model.encode_batch(waveform, normalize=True)

    embedding = embedding.squeeze().detach().cpu().numpy()

    predictions.append({
        "start_sec": round(start_sec, 3),
        "end_sec": round(end_sec, 3),
        "embedding": np.round(
            embedding.astype(np.float32), 6
        ).tolist()
    })

audio_metadata = common.get_audio_metadata(
    str(audio_path),
    dataset=common.get_dataset_name()
)

output_path = common.save_task_json(
    task_name="speech_turn_representation",
    audio_metadata=audio_metadata,
    predictions=predictions,
    metadata={
        "model": "Fine-tuned SpeechBrain ECAPA-TDNN",
        "representation": "speaker embedding",
        "source": "Fine-tuned on ES2002b AMI speaker labels",
        "training_checkpoint": str(checkpoint_path),
        "embedding_normalized": True,
        "vad_source": vad_path.name,
        "candidate_change_points": len(change_points),
        "speech_regions": len(speech_regions)
    }
)

print("Speech-turn representation completed.")
print("Number of embeddings:", len(predictions))
print("Embedding dimensions:",
      len(predictions[0]["embedding"]) if predictions else 0)
print("Saved output:", output_path)

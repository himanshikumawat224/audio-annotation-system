
"""
PURPOSE:
Group speech turns into speaker clusters using their speaker embeddings.

WHAT THIS CODE DOES:
1. Loads the embeddings saved by speech_turn_representation.
2. Converts the embeddings into a numerical matrix.
3. Calculates distances between embeddings.
4. Applies agglomerative hierarchical clustering.
5. Uses a configurable speaker count for clustering.
6. Saves each turn's timestamps and cluster ID as JSON.

NOTE:
This script uses pretrained embeddings and unsupervised clustering.
For the current AMI ES2006d recording, four speakers are used as a
baseline because the recording annotations identify four speakers.
Producing four clusters does not guarantee correct speaker assignments.
"""

import sys
import json
from pathlib import Path
from importlib import import_module

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

common = import_module("common")

audio_path = common.get_audio_path()
input_path = common.find_task_json(
    "speech_turn_representation", audio_path.stem
)

with input_path.open("r", encoding="utf-8") as file:
    representation_data = json.load(file)

turns = representation_data["predictions"]

if not turns:
    raise ValueError("The input JSON contains no speech-turn embeddings.")

# Keep only records with valid, non-empty embeddings.
valid_turns = [
    turn for turn in turns
    if turn.get("embedding")
    and turn.get("start_sec") is not None
    and turn.get("end_sec") is not None
]

if not valid_turns:
    raise ValueError("No valid embeddings were found.")

# Convert embeddings into a 2D matrix: one row per speech turn.
embeddings = np.asarray(
    [turn["embedding"] for turn in valid_turns],
    dtype=np.float64
)

if embeddings.ndim != 2 or len(embeddings) < 2:
    raise ValueError("At least two valid embeddings are required.")

if not np.isfinite(embeddings).all():
    raise ValueError("Embeddings contain invalid numeric values.")

# Hierarchical clustering with cosine distance.
distances = pdist(embeddings, metric="cosine")
Z = linkage(distances, method="average")

# If the number of speakers is known, use it. Otherwise use a configurable
# cosine-distance cut. This is an estimate, not a guarantee of speaker count.
num_speakers = common.get_num_speakers()
if num_speakers is not None:
    cluster_labels = fcluster(Z, t=num_speakers, criterion="maxclust")
    clustering_mode = "known speaker count (maxclust)"
else:
    import os
    distance_threshold = float(os.environ.get("DIARIZATION_CLUSTER_DISTANCE_THRESHOLD", "0.35"))
    if not 0 < distance_threshold < 2:
        raise ValueError("DIARIZATION_CLUSTER_DISTANCE_THRESHOLD must be between 0 and 2.")
    cluster_labels = fcluster(Z, t=distance_threshold, criterion="distance")
    clustering_mode = "estimated speaker count (cosine-distance threshold heuristic)"

# Create JSON-friendly output records.
predictions = []

for turn, cluster_id in zip(valid_turns, cluster_labels):
    predictions.append({
        "start_sec": round(float(turn["start_sec"]), 3),
        "end_sec": round(float(turn["end_sec"]), 3),
        "cluster_id": int(cluster_id)
    })

# Retrieve audio metadata from the original recording.
audio_metadata = common.get_audio_metadata(
    str(audio_path),
    dataset=common.get_dataset_name()
)

output_path = common.save_task_json(
    task_name="speech_turn_clustering",
    audio_metadata=audio_metadata,
    predictions=predictions,
    metadata={
        "method": "agglomerative hierarchical clustering",
        "distance_metric": "cosine",
        "linkage_method": "average",
        "num_speakers_requested": num_speakers,
        "num_speakers_estimated": int(len(set(cluster_labels))),
        "clustering_mode": clustering_mode,
        "distance_threshold": (distance_threshold if num_speakers is None else None),
        "embedding_source": input_path.name
    }
)

print("Speech-turn clustering completed.")
print("Number of turns clustered:", len(predictions))
print("Number of clusters produced:",
      len(set(item["cluster_id"] for item in predictions)))
print("Cluster distribution:")

for cluster_id in sorted(set(item["cluster_id"] for item in predictions)):
    count = sum(
        item["cluster_id"] == cluster_id for item in predictions
    )
    print(f"Cluster {cluster_id}: {count} turns")

print("Saved output:", output_path)

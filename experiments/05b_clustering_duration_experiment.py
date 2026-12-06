import sys
import json
from pathlib import Path
from importlib import import_module

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

common = import_module("common")

# Load the audio and Task 4 speaker embeddings.
audio_path = common.get_audio_path()
input_path = common.find_task_json(
    "speech_turn_representation", audio_path.stem
)

with input_path.open("r", encoding="utf-8") as file:
    representation_data = json.load(file)

turns = representation_data["predictions"]

# Experiment: retain only speech turns of at least 2 seconds.
MIN_DURATION = 2.0

valid_turns = [
    turn for turn in turns
    if turn.get("embedding")
    and turn.get("start_sec") is not None
    and turn.get("end_sec") is not None
    and turn["end_sec"] - turn["start_sec"] >= MIN_DURATION
]

if len(valid_turns) < 2:
    raise ValueError("At least two eligible turns are required.")

# Convert embeddings into a matrix.
embeddings = np.asarray(
    [turn["embedding"] for turn in valid_turns],
    dtype=np.float64
)

if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
    raise ValueError("Invalid embedding matrix.")

# Perform hierarchical clustering using cosine distance.
distances = pdist(embeddings, metric="cosine")
Z = linkage(distances, method="average")

# Use the known four-speaker count for this experiment.
NUM_SPEAKERS = 4
cluster_labels = fcluster(
    Z, t=NUM_SPEAKERS, criterion="maxclust"
)

# Prepare output records.
predictions = []

for turn, cluster_id in zip(valid_turns, cluster_labels):
    predictions.append({
        "start_sec": round(float(turn["start_sec"]), 3),
        "end_sec": round(float(turn["end_sec"]), 3),
        "cluster_id": int(cluster_id)
    })

audio_metadata = common.get_audio_metadata(
    str(audio_path),
    dataset=common.get_dataset_name()
)

# Save separately; do not overwrite the original Task 5 output.
output_path = common.save_task_json(
    task_name="speech_turn_clustering_duration_experiment",
    audio_metadata=audio_metadata,
    predictions=predictions,
    metadata={
        "method": "agglomerative hierarchical clustering",
        "distance_metric": "cosine",
        "linkage_method": "average",
        "num_speakers_requested": NUM_SPEAKERS,
        "min_turn_duration_sec": MIN_DURATION,
        "num_turns_before_filtering": len(turns),
        "num_turns_after_filtering": len(valid_turns),
        "num_turns_excluded": len(turns) - len(valid_turns),
        "experiment": "minimum 2-second turn duration"
    }
)

print("Duration-based clustering experiment completed.")
print("Turns before filtering:", len(turns))
print("Turns clustered:", len(predictions))
print("Turns excluded:", len(turns) - len(valid_turns))
print("Clusters produced:", len(set(cluster_labels)))
print("Cluster distribution:")

for cluster_id in sorted(set(cluster_labels)):
    count = sum(label == cluster_id for label in cluster_labels)
    print(f"Cluster {cluster_id}: {count} turns")

print("Saved output:", output_path)
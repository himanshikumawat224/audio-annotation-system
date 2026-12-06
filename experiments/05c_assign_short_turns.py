
"""
Task 5C: Assign short speaker turns using long-turn cluster centroids.

This is a separate experiment. It does not modify the original
speaker-turn clustering script or its output.
"""

import numpy as np

from common import (
    get_audio_path,
    get_audio_metadata,
    find_task_json,
    save_task_json,
)

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

MIN_DURATION = 2.0
TASK_NAME = "speech_turn_clustering_all_turns_experiment"

audio_path = get_audio_path()
audio_metadata = get_audio_metadata(audio_path)
recording_id = audio_metadata["recording_id"]

# Task 4: all speaker-turn embeddings
embedding_path = find_task_json(
    "speech_turn_representation",
    recording_id
)

# Previous experiment: cluster IDs for turns >= 2 seconds
cluster_path = find_task_json(
    "speech_turn_clustering_duration_experiment",
    recording_id
)


# ---------------------------------------------------------
# 2. Load JSON files
# ---------------------------------------------------------

import json

with open(embedding_path, "r", encoding="utf-8") as f:
    embedding_data = json.load(f)

with open(cluster_path, "r", encoding="utf-8") as f:
    cluster_data = json.load(f)

all_turns = embedding_data["predictions"]
long_turn_clusters = cluster_data["predictions"]

print("Total Task 4 turns:", len(all_turns))
print("Long turns already clustered:", len(long_turn_clusters))


# ---------------------------------------------------------
# 3. Match long turns with their embeddings
# ---------------------------------------------------------

def turn_key(turn):
    return (
        round(float(turn["start_sec"]), 3),
        round(float(turn["end_sec"]), 3)
    )


embedding_lookup = {
    turn_key(turn): turn
    for turn in all_turns
}

cluster_lookup = {}

for turn in long_turn_clusters:
    key = turn_key(turn)

    if key not in embedding_lookup:
        raise ValueError(
            f"Could not find embedding for turn: {key}"
        )

    cluster_id = int(turn["cluster_id"])
    embedding = np.asarray(
        embedding_lookup[key]["embedding"],
        dtype=np.float64
    )

    if not np.isfinite(embedding).all():
        raise ValueError(f"Invalid embedding for turn: {key}")

    norm = np.linalg.norm(embedding)

    if norm == 0:
        raise ValueError(f"Zero embedding for turn: {key}")

    # Normalize before calculating cluster centroids
    cluster_lookup[key] = (cluster_id, embedding / norm)


if len(cluster_lookup) != len(long_turn_clusters):
    raise ValueError("Some long turns were not matched uniquely.")


# ---------------------------------------------------------
# 4. Calculate one centroid for each speaker cluster
# ---------------------------------------------------------

cluster_embeddings = {}

for key, (cluster_id, embedding) in cluster_lookup.items():
    cluster_embeddings.setdefault(cluster_id, []).append(embedding)


centroids = {}

for cluster_id, vectors in cluster_embeddings.items():
    centroid = np.mean(vectors, axis=0)
    norm = np.linalg.norm(centroid)

    if norm == 0:
        raise ValueError(
            f"Centroid for cluster {cluster_id} has zero norm."
        )

    centroids[cluster_id] = centroid / norm


print("\nCentroids created:", len(centroids))
print("Cluster IDs:", sorted(centroids))


# ---------------------------------------------------------
# 5. Preserve long turns and assign short turns
# ---------------------------------------------------------

predictions = []

assigned_short = 0
preserved_long = 0

for turn in all_turns:
    key = turn_key(turn)

    start = float(turn["start_sec"])
    end = float(turn["end_sec"])
    duration = end - start

    if duration <= 0:
        raise ValueError(f"Invalid turn duration: {key}")

    embedding = np.asarray(
        turn["embedding"],
        dtype=np.float64
    )

    if not np.isfinite(embedding).all():
        raise ValueError(f"Invalid embedding: {key}")

    norm = np.linalg.norm(embedding)

    if norm == 0:
        raise ValueError(f"Zero embedding: {key}")

    embedding = embedding / norm

    if duration >= MIN_DURATION:
        # Keep the original cluster assignment
        if key not in cluster_lookup:
            raise ValueError(
                f"Long turn missing from duration experiment: {key}"
            )

        cluster_id = cluster_lookup[key][0]
        preserved_long += 1

    else:
        # Compare short turn with each cluster centroid
        similarities = {
            cluster_id: float(np.dot(embedding, centroid))
            for cluster_id, centroid in centroids.items()
        }

        cluster_id = max(
            similarities,
            key=similarities.get
        )

        assigned_short += 1

    predictions.append({
        "start_sec": round(start, 3),
        "end_sec": round(end, 3),
        "cluster_id": int(cluster_id)
    })


# ---------------------------------------------------------
# 6. Save complete experiment output
# ---------------------------------------------------------

cluster_counts = {}

for turn in predictions:
    cluster_id = turn["cluster_id"]
    cluster_counts[cluster_id] = (
        cluster_counts.get(cluster_id, 0) + 1
    )

metadata = {
    "method": "Cosine similarity to normalized long-turn centroids",
    "minimum_duration_sec": MIN_DURATION,
    "long_turns_preserved": preserved_long,
    "short_turns_assigned": assigned_short,
    "centroid_source_turns": len(long_turn_clusters),
    "number_of_clusters": len(centroids),
    "note": (
        "Experimental assignment. Short turns are assigned to the "
        "nearest centroid calculated from the previously clustered "
        "long turns. This is not an independent accuracy evaluation."
    )
}

save_task_json(
    task_name=TASK_NAME,
    audio_metadata=audio_metadata,
    predictions=predictions,
    metadata=metadata
)

print("\nExperiment completed.")
print("Total turns:", len(predictions))
print("Long turns preserved:", preserved_long)
print("Short turns assigned:", assigned_short)
print("Cluster distribution:")

for cluster_id in sorted(cluster_counts):
    print(
        f"Cluster {cluster_id}: "
        f"{cluster_counts[cluster_id]} turns"
    )

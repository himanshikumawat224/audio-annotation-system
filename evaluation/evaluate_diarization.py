import json
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------
PROJECT = Path(__file__).resolve().parent.parent
ANNOTATION_DIR = Path(
    "/Users/khushigoyal/Documents/CDAC Internship/"
    "ami_public_manual_1.6.2/segments"
)
PREDICTION_FILE = PROJECT / "outputs/json/ES2002a.Mix-Headset_speech_turn_clustering.json"

# --------------------------------------------------
# 2. Load predicted diarization turns
# --------------------------------------------------
with open(PREDICTION_FILE, "r") as f:
    data = json.load(f)

predictions = data["predictions"]
print("Predicted turns:", len(predictions))
print("Predicted clusters:", len(set(p["cluster_id"] for p in predictions)))

# --------------------------------------------------
# 3. Load reference segments for speakers A, B, C, D
# --------------------------------------------------
reference = []

for speaker in ["A", "B", "C", "D"]:
    xml_file = ANNOTATION_DIR / f"ES2002a.{speaker}.segments.xml"

    if not xml_file.exists():
        raise FileNotFoundError(f"Missing annotation file: {xml_file}")

    root = ET.parse(xml_file).getroot()
    count = 0

    for seg in root.iter():
        if seg.tag.split("}")[-1] != "segment":
            continue

        start = seg.attrib.get("transcriber_start")
        end = seg.attrib.get("transcriber_end")

        if start is None or end is None:
            continue

        start, end = float(start), float(end)

        if end > start:
            reference.append({
                "start": start,
                "end": end,
                "speaker": speaker
            })
            count += 1

    print(f"Speaker {speaker}: {count} reference segments")

print("Total reference segments:", len(reference))

# --------------------------------------------------
# 4. Evaluate only time covered by predicted turns.
#    Use small time frames and ignore reference overlap
#    for the single-speaker mapping calculation.
# --------------------------------------------------
duration = float(data["audio"]["duration_sec"])
frame_sec = 0.02  # 20 ms
n_frames = int(np.ceil(duration / frame_sec))

ref_labels = np.full(n_frames, "", dtype=object)
pred_labels = np.full(n_frames, "", dtype=object)

# Assign reference labels. Frames with overlapping
# reference speakers are marked "OVERLAP" and excluded
# from the single-speaker mapping score.
ref_sets = [set() for _ in range(n_frames)]

for seg in reference:
    i0 = max(0, int(seg["start"] / frame_sec))
    i1 = min(n_frames, int(np.ceil(seg["end"] / frame_sec)))
    for i in range(i0, i1):
        ref_sets[i].add(seg["speaker"])

for i, speakers in enumerate(ref_sets):
    if len(speakers) == 1:
        ref_labels[i] = next(iter(speakers))
    elif len(speakers) > 1:
        ref_labels[i] = "OVERLAP"

# Assign predicted cluster labels
for turn in predictions:
    i0 = max(0, int(turn["start_sec"] / frame_sec))
    i1 = min(n_frames, int(np.ceil(turn["end_sec"] / frame_sec)))
    for i in range(i0, i1):
        pred_labels[i] = str(turn["cluster_id"])

# Keep frames where there is both a prediction and
# exactly one reference speaker.
valid = (ref_labels != "") & (ref_labels != "OVERLAP") & (pred_labels != "")
ref = ref_labels[valid]
pred = pred_labels[valid]

if len(ref) == 0:
    raise RuntimeError("No matching non-overlap speech frames found.")

# --------------------------------------------------
# 5. Build a reference-speaker vs predicted-cluster
#    overlap table, then find the best one-to-one map.
# --------------------------------------------------
speakers = sorted(set(ref))
clusters = sorted(set(pred))

counts = np.zeros((len(speakers), len(clusters)), dtype=np.int64)

speaker_index = {s: i for i, s in enumerate(speakers)}
cluster_index = {c: i for i, c in enumerate(clusters)}

for r, p in zip(ref, pred):
    counts[speaker_index[r], cluster_index[p]] += 1

rows, cols = linear_sum_assignment(-counts)
mapping = {clusters[c]: speakers[r] for r, c in zip(rows, cols)}

print("\nBest one-to-one cluster mapping:")
for cluster, speaker in sorted(mapping.items()):
    print(f"Cluster {cluster} -> Speaker {speaker}")

# --------------------------------------------------
# 6. Frame accuracy after mapping
# --------------------------------------------------
mapped = np.array([mapping.get(p, "UNMAPPED") for p in pred])
accuracy = np.mean(mapped == ref)

print(f"\nEvaluated non-overlap speech duration: {len(ref) * frame_sec:.2f} sec")
print(f"Frame accuracy after one-to-one mapping: {accuracy:.4f} ({accuracy * 100:.2f}%)")

# --------------------------------------------------
# 7. Cluster purity (many clusters may map to one
#    speaker, so this is a separate diagnostic).
# --------------------------------------------------
cluster_correct = 0
for c in clusters:
    idx = pred == c
    if np.any(idx):
        cluster_correct += Counter(ref[idx]).most_common(1)[0][1]

purity = cluster_correct / len(ref)
print(f"Cluster purity: {purity:.4f} ({purity * 100:.2f}%)")

print("\nReference speech frames excluded due to overlap:",
      int(np.sum(ref_labels == "OVERLAP")))
print("Frames with reference speech but no prediction:",
      int(np.sum((ref_labels != "") & (pred_labels == ""))))
print("\nNote: these are frame-level diagnostics, not official DER.")

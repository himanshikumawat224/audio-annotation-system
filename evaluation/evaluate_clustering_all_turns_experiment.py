
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

CLUSTER_FILE = (
    BASE_DIR / "outputs/json/"
    "ES2002a.Mix-Headset_speech_turn_clustering_all_turns_experiment.json"
)

ANNOTATION_DIR = Path(
    "/Users/khushigoyal/Documents/CDAC INTERNSHIP/"
    "ami_public_manual_1.6.2/segments"
)

# --------------------------------------------------
# 2. Load predicted clusters
# --------------------------------------------------

with open(CLUSTER_FILE) as f:
    clustering_data = json.load(f)

predictions = clustering_data["predictions"]

# --------------------------------------------------
# 3. Load AMI reference speaker segments
# --------------------------------------------------

reference_segments = []

for speaker in ["A", "B", "C", "D"]:
    xml_path = (
        ANNOTATION_DIR /
        f"ES2002a.{speaker}.segments.xml"
    )

    root = ET.parse(xml_path).getroot()

    for segment in root.iter():
        if segment.tag.split("}")[-1] != "segment":
            continue

        start = float(segment.attrib["transcriber_start"])
        end = float(segment.attrib["transcriber_end"])

        reference_segments.append({
            "speaker": speaker,
            "start": start,
            "end": end
        })

# --------------------------------------------------
# 4. Compare each predicted turn with reference
# --------------------------------------------------

overlap_table = defaultdict(lambda: defaultdict(float))
unmatched_turns = 0

for prediction in predictions:
    pred_start = prediction["start_sec"]
    pred_end = prediction["end_sec"]
    cluster = prediction["cluster_id"]

    overlaps = defaultdict(float)

    for reference in reference_segments:
        overlap = max(
            0,
            min(pred_end, reference["end"])
            - max(pred_start, reference["start"])
        )

        if overlap > 0:
            overlaps[reference["speaker"]] += overlap

    if not overlaps:
        unmatched_turns += 1
        continue

    # Assign the turn to the speaker with the
    # greatest total temporal overlap.
    best_speaker = max(overlaps, key=overlaps.get)

    overlap_table[cluster][best_speaker] += overlaps[best_speaker]

# --------------------------------------------------
# 5. Display cluster-versus-speaker table
# --------------------------------------------------

print("\nCLUSTER VS REFERENCE SPEAKER OVERLAP")
print("Rows = predicted clusters")
print("Columns = AMI speakers A, B, C, D\n")

speakers = ["A", "B", "C", "D"]

print(f"{'Cluster':<12}", end="")
for speaker in speakers:
    print(f"{speaker:>12}", end="")
print()

for cluster in sorted(overlap_table):
    print(f"{cluster:<12}", end="")
    for speaker in speakers:
        value = overlap_table[cluster][speaker]
        print(f"{value:>12.2f}", end="")
    print()

print("\nUnmatched predicted turns:", unmatched_turns)

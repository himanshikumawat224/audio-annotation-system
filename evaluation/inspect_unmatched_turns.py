
import json
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CLUSTER_FILE = (
    BASE_DIR / "outputs/json/"
    "ES2002a.Mix-Headset_speech_turn_clustering_all_turns_experiment.json"
)

ANNOTATION_DIR = Path(
    "/Users/khushigoyal/Documents/CDAC INTERNSHIP/"
    "ami_public_manual_1.6.2/segments"
)

with open(CLUSTER_FILE, encoding="utf-8") as f:
    predictions = json.load(f)["predictions"]

reference_segments = []

for speaker in ["A", "B", "C", "D"]:
    xml_path = ANNOTATION_DIR / f"ES2002a.{speaker}.segments.xml"
    root = ET.parse(xml_path).getroot()

    for segment in root.iter():
        if segment.tag.split("}")[-1] == "segment":
            reference_segments.append({
                "speaker": speaker,
                "start": float(segment.attrib["transcriber_start"]),
                "end": float(segment.attrib["transcriber_end"])
            })

unmatched = []

for pred in predictions:
    start = float(pred["start_sec"])
    end = float(pred["end_sec"])

    total_overlap = 0.0

    for ref in reference_segments:
        overlap = max(
            0.0,
            min(end, ref["end"]) - max(start, ref["start"])
        )
        total_overlap += overlap

    if total_overlap == 0:
        unmatched.append(pred)

print("Total predicted turns:", len(predictions))
print("Unmatched turns:", len(unmatched))

print("\nFirst 20 unmatched turns:")
for turn in unmatched[:20]:
    duration = turn["end_sec"] - turn["start_sec"]
    print(
        f"Start: {turn['start_sec']:.3f}, "
        f"End: {turn['end_sec']:.3f}, "
        f"Duration: {duration:.3f}s, "
        f"Cluster: {turn['cluster_id']}"
    )

print("\nUnmatched turn duration summary:")
if unmatched:
    durations = [
        turn["end_sec"] - turn["start_sec"]
        for turn in unmatched
    ]
    print("Shortest:", round(min(durations), 3), "seconds")
    print("Longest:", round(max(durations), 3), "seconds")
    print("Average:", round(sum(durations) / len(durations), 3), "seconds")

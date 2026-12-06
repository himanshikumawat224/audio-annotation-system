
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict
import json

PROJECT_DIR = Path("/Users/khushigoyal/Downloads/Speech_diarization")

ANNOTATION_DIR = Path(
    "/Users/khushigoyal/Documents/CDAC INTERNSHIP/"
    "ami_public_manual_1.6.2/segments"
)

RECORDING_ID = "ES2002a"
all_segments = []

# Load all speaker annotations
for speaker in ["A", "B", "C", "D"]:
    xml_path = ANNOTATION_DIR / f"{RECORDING_ID}.{speaker}.segments.xml"
    root = ET.parse(xml_path).getroot()

    for segment in root.iter():
        if segment.tag.split("}")[-1] != "segment":
            continue

        start = segment.attrib.get("transcriber_start")
        end = segment.attrib.get("transcriber_end")

        if start is not None and end is not None:
            all_segments.append({
                "speaker": speaker,
                "start_sec": float(start),
                "end_sec": float(end)
            })

# Group segment starts and ends by timestamp
starts = defaultdict(set)
ends = defaultdict(set)

for segment in all_segments:
    starts[segment["start_sec"]].add(segment["speaker"])
    ends[segment["end_sec"]].add(segment["speaker"])

timestamps = sorted(set(starts) | set(ends))

active_speakers = set()
change_points = []

for timestamp in timestamps:
    # Remove speakers whose segments end at this timestamp
    ending_speakers = ends[timestamp]

    for speaker in ending_speakers:
        # Keep speaker active if another segment for them continues
        # beyond this timestamp.
        continues = any(
            s["speaker"] == speaker
            and s["start_sec"] <= timestamp
            and s["end_sec"] > timestamp
            for s in all_segments
        )
        if not continues:
            active_speakers.discard(speaker)

    # Find speakers starting at this timestamp
    starting_speakers = starts[timestamp]
    new_speakers = starting_speakers - active_speakers

    # A new speaker starting while someone is already active
    # represents a speaker-change event, including overlap.
    if active_speakers and new_speakers:
        change_points.append({
            "time_sec": timestamp,
            "from_speakers": sorted(active_speakers),
            "to_speakers": sorted(active_speakers | new_speakers),
            "new_speakers": sorted(new_speakers)
        })

    active_speakers.update(starting_speakers)

output = {
    "recording_id": RECORDING_ID,
    "method": "AMI annotated speaker activity onset transitions, including overlap",
    "total_speaker_segments": len(all_segments),
    "total_change_points": len(change_points),
    "speaker_change_ground_truth": change_points
}

output_path = (
    PROJECT_DIR / "outputs" / "json"
    / "ES2002a_speaker_change_ground_truth.json"
)
output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open("w") as f:
    json.dump(output, f, indent=2)

print("Corrected ground-truth extraction completed.")
print("Total speaker segments:", len(all_segments))
print("Ground-truth change events:", len(change_points))
print("First 15 change events:")

for event in change_points[:15]:
    print(event)

print("Saved to:", output_path.resolve())


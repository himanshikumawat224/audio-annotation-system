import json
import xml.etree.ElementTree as ET
from pathlib import Path

from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate


# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

BASE_DIR = Path("/Users/khushigoyal/Documents/CDAC INTERNSHIP")

CLUSTER_FILE = Path(
    "outputs/json/"
    "ES2002a.Mix-Headset_speech_turn_clustering_all_turns_experiment.json"
)

ANNOTATION_DIR = BASE_DIR / "ami_public_manual_1.6.2" / "segments"


# --------------------------------------------------
# 2. Evaluation time range
# --------------------------------------------------

# Based on the first and last reference segment
START_TIME = 50.163
END_TIME = 1110.243

uem = Timeline(segments=[Segment(START_TIME, END_TIME)])


# --------------------------------------------------
# 3. Load reference speaker annotations
# --------------------------------------------------

reference = Annotation(uri="ES2002a_reference")

for speaker in ["A", "B", "C", "D"]:

    xml_file = ANNOTATION_DIR / f"ES2002a.{speaker}.segments.xml"

    root = ET.parse(xml_file).getroot()

    for element in root.iter():

        if element.tag.split("}")[-1] != "segment":
            continue

        start = float(element.attrib["transcriber_start"])
        end = float(element.attrib["transcriber_end"])

        # Keep only the part inside the evaluation window
        start = max(start, START_TIME)
        end = min(end, END_TIME)

        if end > start:
            reference[Segment(start, end)] = speaker


# --------------------------------------------------
# 4. Load predicted clustering results
# --------------------------------------------------

with open(CLUSTER_FILE, "r") as file:
    data = json.load(file)

hypothesis = Annotation(uri="ES2002a_hypothesis")

for index, turn in enumerate(data["predictions"]):

    start = max(float(turn["start_sec"]), START_TIME)
    end = min(float(turn["end_sec"]), END_TIME)

    if end <= start:
        continue

    cluster = f"Cluster_{turn['cluster_id']}"

    hypothesis[Segment(start, end), index] = cluster


# --------------------------------------------------
# 5. Calculate DER
# --------------------------------------------------

der_metric = DiarizationErrorRate(
    collar=0.25,
    skip_overlap=False
)

der = der_metric(reference, hypothesis, uem=uem)

components = der_metric.compute_components(
    reference,
    hypothesis,
    uem=uem
)


# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

print("\n========== DIARIZATION EVALUATION ==========")

print(f"Evaluation window: {START_TIME:.3f} - {END_TIME:.3f} seconds")
print(f"Reference speakers: {len(reference.labels())}")
print(f"Predicted clusters: {len(hypothesis.labels())}")

print(f"\nDiarization Error Rate (DER): {der:.4f}")
print(f"DER percentage: {der * 100:.2f}%")

print("\nDER components:")
for name, value in components.items():
    print(f"{name}: {value}")

print("\n============================================")

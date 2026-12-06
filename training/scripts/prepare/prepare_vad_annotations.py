
import csv
import os
import xml.etree.ElementTree as ET

import soundfile as sf


# Folder containing the audio files and speaker XML annotations.
BASE_DIR = os.path.expanduser("~/Documents/CDAC INTERNSHIP")

# Output folder inside the current project.
OUTPUT_DIR = os.path.join("outputs", "vad_training")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MEETINGS = ["ES2002a", "ES2002b"]
SPEAKERS = ["A", "B", "C", "D"]


def read_speech_intervals(meeting, duration):
    """Read and combine the speech intervals of all four speakers."""

    intervals = []

    for speaker in SPEAKERS:
        xml_path = os.path.join(
            BASE_DIR, f"{meeting}.{speaker}.segments.xml"
        )

        if not os.path.isfile(xml_path):
            raise FileNotFoundError(
                f"Missing annotation file: {xml_path}"
            )

        root = ET.parse(xml_path).getroot()

        for element in root.iter():
            # Match segment tags even if an XML namespace is present.
            if element.tag.split("}")[-1] != "segment":
                continue

            start = element.attrib.get("transcriber_start")
            end = element.attrib.get("transcriber_end")

            if start is None or end is None:
                continue

            start = float(start)
            end = float(end)

            # Ignore invalid intervals and clip to the audio duration.
            start = max(0.0, start)
            end = min(duration, end)

            if end > start:
                intervals.append((start, end))

    # Sort all speakers' intervals by start time.
    intervals.sort(key=lambda item: item[0])

    # Merge overlapping intervals so simultaneous speakers count
    # as one continuous Speech interval.
    merged = []

    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], end)
            )
        else:
            merged.append((start, end))

    return merged


def create_vad_timeline(speech_intervals, duration):
    """Fill gaps between speech intervals with No-speech labels."""

    timeline = []
    cursor = 0.0

    for start, end in speech_intervals:
        if start > cursor:
            timeline.append((cursor, start, "No-speech"))

        timeline.append((start, end, "Speech"))
        cursor = end

    if cursor < duration:
        timeline.append((cursor, duration, "No-speech"))

    return timeline


all_rows = []

for meeting in MEETINGS:
    audio_path = os.path.join(
        BASE_DIR, f"{meeting}.Mix-Headset.wav"
    )

    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Missing audio: {audio_path}")

    audio_info = sf.info(audio_path)
    duration = audio_info.duration

    if audio_info.samplerate != 16000:
        raise ValueError(
            f"{meeting} is not 16 kHz: {audio_info.samplerate}"
        )

    speech_intervals = read_speech_intervals(meeting, duration)
    timeline = create_vad_timeline(speech_intervals, duration)

    for start, end, label in timeline:
        all_rows.append({
            "Recording": meeting,
            "Start": round(start, 3),
            "End": round(end, 3),
            "Label": label
        })

    speech_duration = sum(
        end - start for start, end in speech_intervals
    )

    print(f"\n{meeting}")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Merged speech intervals: {len(speech_intervals)}")
    print(f"Speech: {speech_duration:.2f} seconds")
    print(f"No-speech: {duration - speech_duration:.2f} seconds")
    print(f"Timeline rows: {len(timeline)}")

output_path = os.path.join(OUTPUT_DIR, "vad_segments.csv")

with open(output_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["Recording", "Start", "End", "Label"]
    )
    writer.writeheader()
    writer.writerows(all_rows)

print("\nGround-truth labels saved to:")
print(os.path.abspath(output_path))

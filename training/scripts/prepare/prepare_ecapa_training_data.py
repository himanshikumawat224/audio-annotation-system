
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import soundfile as sf

# --------------------------------------------------
# Paths and settings
# --------------------------------------------------
BASE_DIR = Path.home() / "Documents/CDAC INTERNSHIP"
ANNOTATION_DIR = BASE_DIR / "ami_public_manual_1.6.2" / "segments"

OUTPUT_DIR = Path("outputs/ecapa_training_data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAINING_MEETING = "ES2002b"
EVALUATION_MEETING = "ES2002a"

WINDOW_SECONDS = 3.0
MIN_WINDOW_SECONDS = 1.5
STEP_SECONDS = 1.5

SPEAKERS = ("A", "B", "C", "D")


def read_segments(meeting):
    """Read valid speaker-labelled intervals from AMI XML."""
    intervals = []

    for speaker in SPEAKERS:
        xml_path = ANNOTATION_DIR / f"{meeting}.{speaker}.segments.xml"

        if not xml_path.exists():
            raise FileNotFoundError(f"Missing annotation: {xml_path}")

        root = ET.parse(xml_path).getroot()

        for segment in root.findall(".//segment"):
            try:
                start = float(segment.attrib["transcriber_start"])
                end = float(segment.attrib["transcriber_end"])
            except (KeyError, ValueError):
                continue

            if end > start:
                intervals.append({
                    "start": start,
                    "end": end,
                    "speaker": speaker,
                })

    return intervals


def make_clean_regions(intervals, audio_duration):
    """
    Keep intervals with exactly one annotated active speaker.
    Overlap and unannotated gaps are excluded.
    """
    boundaries = sorted({
        t
        for item in intervals
        for t in (item["start"], item["end"])
        if 0 <= t <= audio_duration
    })

    regions = []

    for left, right in zip(boundaries, boundaries[1:]):
        if right <= left:
            continue

        midpoint = (left + right) / 2
        active_speakers = {
            item["speaker"]
            for item in intervals
            if item["start"] <= midpoint < item["end"]
        }

        if len(active_speakers) != 1:
            continue

        speaker = next(iter(active_speakers))

        # Merge adjacent intervals only when the speaker is unchanged.
        if (
            regions
            and regions[-1]["speaker"] == speaker
            and abs(regions[-1]["end"] - left) < 1e-6
        ):
            regions[-1]["end"] = right
        else:
            regions.append({
                "start": left,
                "end": right,
                "speaker": speaker,
            })

    return regions


def make_windows(regions):
    """Create windows and retain each window's source-region ID."""
    windows = []

    for region_id, region in enumerate(regions):
        start = region["start"]
        end = region["end"]
        duration = end - start

        if duration < MIN_WINDOW_SECONDS:
            continue

        window_length = min(WINDOW_SECONDS, duration)
        last_start = end - window_length
        current = start

        # Save windows within this region.
        region_windows = []

        while current < last_start - 1e-6:
            region_windows.append({
                "region_id": region_id,
                "start": current,
                "end": current + window_length,
                "duration": window_length,
                "speaker": region["speaker"],
            })
            current += STEP_SECONDS

        # Cover the end of the region without duplicating a window.
        final_start = max(start, last_start)

        if not any(
            abs(item["start"] - final_start) < 1e-6
            and abs(item["end"] - end) < 1e-6
            for item in region_windows
        ):
            region_windows.append({
                "region_id": region_id,
                "start": final_start,
                "end": end,
                "duration": end - final_start,
                "speaker": region["speaker"],
            })

        windows.extend(region_windows)

    return windows


def build_manifest(meeting):
    audio_path = BASE_DIR / f"{meeting}.Mix-Headset.wav"

    if not audio_path.exists():
        raise FileNotFoundError(f"Missing audio: {audio_path}")

    info = sf.info(str(audio_path))
    audio_duration = info.frames / info.samplerate

    intervals = read_segments(meeting)

    # Keep only annotations fully inside the audio.
    intervals = [
        item for item in intervals
        if 0 <= item["start"] < item["end"] <= audio_duration
    ]

    regions = make_clean_regions(intervals, audio_duration)
    windows = make_windows(regions)

    for index, window in enumerate(windows):
        window["example_id"] = f"{meeting}_{index:05d}"
        window["meeting"] = meeting
        window["audio_path"] = str(audio_path.resolve())
        window["sample_rate_hz"] = info.samplerate

    return windows


def save_manifest(windows, filename):
    fields = [
        "example_id",
        "meeting",
        "audio_path",
        "region_id",
        "start",
        "end",
        "duration",
        "speaker",
        "sample_rate_hz",
    ]

    output_path = OUTPUT_DIR / filename

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(windows)

    print(f"\nSaved: {output_path.resolve()}")
    print(f"Total windows: {len(windows)}")

    for speaker in SPEAKERS:
        count = sum(item["speaker"] == speaker for item in windows)
        print(f"Speaker {speaker}: {count} windows")

    print(
        "Unique source regions:",
        len({item["region_id"] for item in windows}),
    )


def main():
    # Training and evaluation use different recordings.
    train_windows = build_manifest(TRAINING_MEETING)
    eval_windows = build_manifest(EVALUATION_MEETING)

    save_manifest(train_windows, "train_manifest.csv")
    save_manifest(eval_windows, "eval_manifest.csv")

    print(
        "\nTraining: ES2002b\n"
        "Evaluation: ES2002a\n"
        "Only ES2002b should be used to update model weights."
    )


if __name__ == "__main__":
    main()

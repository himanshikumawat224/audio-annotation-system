
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_DIR = Path(
    "/Users/khushigoyal/Downloads/Speech_diarization"
)

AUDIO_DIR = Path(
    "/Users/khushigoyal/Documents/CDAC INTERNSHIP"
)

ANNOTATION_CSV = (
    PROJECT_DIR / "outputs" / "vad_training" / "vad_segments.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR / "outputs" / "silero_training_data"
)

CLIP_SECONDS = 8


# ============================================================
# 2. RECORDING SPLIT
# Keep meetings separate for a more meaningful evaluation.
# ============================================================

TRAIN_RECORDINGS = ["ES2002a"]
VAL_RECORDINGS = ["ES2002b"]


# ============================================================
# 3. LOAD AND VALIDATE THE ANNOTATIONS
# ============================================================

df = pd.read_csv(ANNOTATION_CSV)

required_columns = {"Recording", "Start", "End", "Label"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"CSV must contain these columns: {required_columns}"
    )

df["Recording"] = df["Recording"].astype(str).str.strip()
df["Label"] = df["Label"].astype(str).str.strip().str.lower()
df["Start"] = pd.to_numeric(df["Start"], errors="raise")
df["End"] = pd.to_numeric(df["End"], errors="raise")

if not df["Label"].isin(["speech", "no-speech"]).all():
    raise ValueError("Unexpected label found in the annotation CSV.")

if (df["Start"] < 0).any() or (df["End"] <= df["Start"]).any():
    raise ValueError("Invalid annotation start/end times.")

print("Annotations loaded:", len(df))
print(df.groupby(["Recording", "Label"]).size())


# ============================================================
# 4. FIND EACH RECORDING'S WAV FILE
# Supports recording names with or without the full filename.
# ============================================================

def find_audio(recording_name):
    candidates = [
        AUDIO_DIR / f"{recording_name}.Mix-Headset.wav",
        AUDIO_DIR / f"{recording_name}.wav",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find audio for {recording_name} in {AUDIO_DIR}"
    )


# ============================================================
# 5. MERGE OVERLAPPING OR TOUCHING SPEECH INTERVALS
# ============================================================

def merge_intervals(intervals):
    if not intervals:
        return []

    intervals = sorted(intervals)
    merged = [list(intervals[0])]

    for start, end in intervals[1:]:
        if start <= merged[-1][1] + 1e-6:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return merged


# ============================================================
# 6. CREATE SHORT WAV CLIPS AND SPEECH TIMESTAMPS
# ============================================================

def prepare_recording(recording_name, split_name):
    audio_path = find_audio(recording_name)

    # Match CSV rows to this recording.
    recording_rows = df[
        df["Recording"].str.contains(
            recording_name, regex=False, case=False
        )
    ].copy()

    if recording_rows.empty:
        raise ValueError(
            f"No annotations found for {recording_name}"
        )

    info = sf.info(str(audio_path))

    if info.samplerate != 16000:
        raise ValueError(
            f"{audio_path.name} is {info.samplerate} Hz; "
            "this script expects 16 kHz audio."
        )

    if info.channels != 1:
        raise ValueError(
            f"{audio_path.name} has {info.channels} channels; "
            "this script expects mono audio."
        )

    duration = info.duration
    clip_dir = OUTPUT_DIR / "clips" / split_name
    clip_dir.mkdir(parents=True, exist_ok=True)

    # Collect speech intervals from the ground-truth CSV.
    speech_intervals = []

    for row in recording_rows.itertuples(index=False):
        if row.Label == "speech":
            start = max(0.0, float(row.Start))
            end = min(duration, float(row.End))

            if end > start:
                speech_intervals.append((start, end))

    speech_intervals = merge_intervals(speech_intervals)

    records = []
    clip_index = 0

    for clip_start in np.arange(0, duration, CLIP_SECONDS):
        clip_end = min(clip_start + CLIP_SECONDS, duration)

        # Read only this section of the audio.
        audio, sample_rate = sf.read(
            str(audio_path),
            start=int(round(clip_start * info.samplerate)),
            stop=int(round(clip_end * info.samplerate)),
            dtype="float32",
        )

        if len(audio) == 0:
            continue

        clip_duration = len(audio) / sample_rate

        clip_name = (
            f"{recording_name}_{int(clip_start):06d}.wav"
        )
        clip_path = clip_dir / clip_name

        sf.write(str(clip_path), audio, sample_rate)

        # Convert full-recording speech timestamps into
        # timestamps relative to this individual clip.
        clip_speech = []

        for speech_start, speech_end in speech_intervals:
            relative_start = max(speech_start, clip_start)
            relative_end = min(speech_end, clip_end)

            if relative_end > relative_start:
                clip_speech.append({
                    "start": round(relative_start - clip_start, 4),
                    "end": round(relative_end - clip_start, 4),
                })

        records.append({
            "audio_path": str(clip_path.resolve()),
            "speech_ts": clip_speech,
        })

        clip_index += 1

    print(
        f"{recording_name}: {duration:.2f}s, "
        f"{clip_index} clips, split={split_name}"
    )

    return records


# ============================================================
# 7. PREPARE TRAINING AND VALIDATION DATASETS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train_records = []

for recording in TRAIN_RECORDINGS:
    train_records.extend(
        prepare_recording(recording, "train")
    )

val_records = []

for recording in VAL_RECORDINGS:
    val_records.extend(
        prepare_recording(recording, "val")
    )


# ============================================================
# 8. SAVE IN THE FEATHER FORMAT EXPECTED BY SILERO
# ============================================================

train_df = pd.DataFrame(
    train_records,
    columns=["audio_path", "speech_ts"],
)

val_df = pd.DataFrame(
    val_records,
    columns=["audio_path", "speech_ts"],
)

train_path = OUTPUT_DIR / "train.feather"
val_path = OUTPUT_DIR / "val.feather"

train_df.to_feather(train_path)
val_df.to_feather(val_path)


# ============================================================
# 9. BASIC VALIDATION
# ============================================================

for name, dataset in [
    ("Training", train_df),
    ("Validation", val_df),
]:
    assert not dataset.empty, f"{name} dataset is empty!"
    assert dataset["audio_path"].map(
        lambda path: Path(path).exists()
    ).all(), f"{name} dataset contains missing audio files!"

    for row in dataset.itertuples(index=False):
        clip_duration = sf.info(row.audio_path).duration

        for interval in row.speech_ts:
            assert 0 <= interval["start"] < interval["end"]
            assert interval["end"] <= clip_duration + 0.01

    print(f"\n{name} dataset:")
    print("  Number of clips:", len(dataset))
    print("  First audio:", dataset.iloc[0]["audio_path"])
    print("  First speech timestamps:", dataset.iloc[0]["speech_ts"])

print("\nDataset preparation completed.")
print("Training file:", train_path)
print("Validation file:", val_path)

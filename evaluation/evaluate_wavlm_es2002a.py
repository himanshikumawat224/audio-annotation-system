
import os
import glob
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoFeatureExtractor, WavLMModel
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ------------------------------------------------------------
# 1. Paths and configuration
# ------------------------------------------------------------
BASE = os.path.expanduser("~/Downloads/Speech_diarization")
MEETING = "ES2002a"

AUDIO_PATH = os.path.expanduser(
    "~/Documents/CDAC INTERNSHIP/ES2002a.Mix-Headset.wav"
)
WORDS_DIR = os.path.expanduser(
    "~/Documents/CDAC INTERNSHIP/ami_public_manual_1.6.2/words"
)
CHECKPOINT = os.path.join(
    BASE, "wavlm_training_outputs", "best_wavlm_speaker_change.pt"
)
OUT_DIR = os.path.join(BASE, "wavlm_es2002a_evaluation")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_NAME = "microsoft/wavlm-base-plus"
SAMPLE_RATE = 16000
WINDOW_SECONDS = 2.0
STRIDE_SECONDS = 1.0
BATCH_SIZE = 2
CHANGE_TOLERANCE = 0.5  # seconds around an annotated transition

# ------------------------------------------------------------
# 2. Device
# ------------------------------------------------------------
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Device:", device)

# ------------------------------------------------------------
# 3. Read all four speaker word annotations
# ------------------------------------------------------------
speaker_words = []

for speaker in ["A", "B", "C", "D"]:
    path = os.path.join(WORDS_DIR, f"{MEETING}.{speaker}.words.xml")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing annotation file: {path}")

    root = ET.parse(path).getroot()
    count = 0

    for elem in root.iter():
        if not elem.tag.endswith("w"):
            continue

        text = (elem.text or "").strip()
        try:
            start = float(elem.attrib["starttime"])
            end = float(elem.attrib["endtime"])
        except (KeyError, ValueError):
            continue

        # Ignore punctuation and invalid/zero-duration words.
        if not text or end <= start:
            continue

        speaker_words.append({
            "speaker": speaker,
            "start": start,
            "end": end,
            "word": text,
        })
        count += 1

    print(f"Speaker {speaker}: {count} timed words")

if not speaker_words:
    raise ValueError("No timed words were loaded from the XML annotations.")

words_df = pd.DataFrame(speaker_words).sort_values(
    ["start", "end"]
).reset_index(drop=True)

words_df.to_csv(
    os.path.join(OUT_DIR, "ES2002a_words_combined.csv"),
    index=False
)

# ------------------------------------------------------------
# 4. Derive speaker transitions from word intervals
# ------------------------------------------------------------
# Each word contributes a speaker-active interval.
# Merge overlapping/nearby intervals from the same speaker into
# speaker turns. A transition is recorded when the active speaker
# changes. Overlapping speech is excluded from transition-label
# generation because its order is ambiguous.

turns = []

for speaker in ["A", "B", "C", "D"]:
    intervals = sorted(
        [
            (row.start, row.end)
            for row in words_df.itertuples()
            if row.speaker == speaker
        ]
    )

    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1] + 0.25:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    for start, end in merged:
        turns.append({
            "speaker": speaker,
            "start": start,
            "end": end,
        })

turns_df = pd.DataFrame(turns).sort_values(
    ["start", "end"]
).reset_index(drop=True)

# Make transition candidates only where the previous turn ends
# before the next turn starts, with a reasonable gap.
transitions = []

for i in range(1, len(turns_df)):
    previous = turns_df.iloc[i - 1]
    current = turns_df.iloc[i]

    if previous["speaker"] == current["speaker"]:
        continue

    gap = current["start"] - previous["end"]

    # Exclude overlapping turns and long silences from transition labels.
    if -0.05 <= gap <= 1.0:
        transition_time = (previous["end"] + current["start"]) / 2
        transitions.append({
            "time": float(transition_time),
            "from_speaker": previous["speaker"],
            "to_speaker": current["speaker"],
            "gap": float(gap),
        })

transitions_df = pd.DataFrame(
    transitions,
    columns=["time", "from_speaker", "to_speaker", "gap"]
)

transitions_df.to_csv(
    os.path.join(OUT_DIR, "ES2002a_transitions.csv"),
    index=False
)

print("Candidate transitions:", len(transitions_df))

# ------------------------------------------------------------
# 5. Load audio
# ------------------------------------------------------------
audio, sr = sf.read(AUDIO_PATH)

if audio.ndim == 2:
    audio = audio.mean(axis=1)

if sr != SAMPLE_RATE:
    raise ValueError(
        f"Audio is {sr} Hz, but this evaluation expects 16000 Hz. "
        "Resample it before continuing."
    )

audio = audio.astype(np.float32)
duration = len(audio) / SAMPLE_RATE
print(f"Audio duration: {duration:.2f} seconds")


# ------------------------------------------------------------
# 6. Create evaluation windows from annotated speaker transitions
# ------------------------------------------------------------
# Positive: 2-second window centered on a speaker transition.
# Negative: stable, single-speaker speech with no transition.
# Positive windows may contain brief silence or overlap.
# Windows with multiple annotated transitions are excluded.

WINDOW_SECONDS = 2.0
HALF_WINDOW = WINDOW_SECONDS / 2
STRIDE_SECONDS = 1.0
SAMPLE_STEP = 0.1

annotation_start = float(words_df["start"].min())
annotation_end = float(words_df["end"].max())

# Audio duration was printed by the existing audio-loading section.
# Use the last annotated time as the upper limit for this evaluation.
evaluation_end = annotation_end


def active_speakers_at(t):
    active = words_df[
        (words_df["start"] <= t) & (words_df["end"] > t)
    ]
    return frozenset(active["speaker"].unique())


def has_overlap(start, end):
    """Return True if multiple speakers overlap at any sampled time."""
    sample_times = np.arange(start + 0.05, end, SAMPLE_STEP)
    return any(
        len(active_speakers_at(t)) > 1
        for t in sample_times
    )


def is_stable_single_speaker(start, end):
    """Require speech throughout the window from one speaker."""
    sample_times = np.arange(start + 0.05, end, SAMPLE_STEP)
    activity_sets = [active_speakers_at(t) for t in sample_times]

    # Reject silence or gaps.
    if any(len(speakers) != 1 for speakers in activity_sets):
        return False

    # Reject speaker changes.
    speaker_ids = [next(iter(s)) for s in activity_sets]
    return len(set(speaker_ids)) == 1


rows = []
seen_windows = set()
excluded_positive_overlap = 0
excluded_positive_multiple = 0
excluded_positive_boundary = 0

# ------------------------------------------------------------
# A. Positive windows: center each window on a transition.
# ------------------------------------------------------------
for _, transition in transitions_df.iterrows():
    transition_time = float(transition["time"])

    start = transition_time - HALF_WINDOW
    end = transition_time + HALF_WINDOW

    # Window must be inside the annotated time span.
    if start < annotation_start or end > evaluation_end:
        excluded_positive_boundary += 1
        continue

    # Do not use windows containing multiple transitions.
    transitions_inside = transitions_df[
        (transitions_df["time"] >= start)
        & (transitions_df["time"] < end)
    ]

    if len(transitions_inside) != 1:
        excluded_positive_multiple += 1
        continue

    # Keep a real annotated transition even if brief overlap occurs.
    # Overlap is reported, not automatically used to discard the event.
    key = (round(start, 3), round(end, 3))

    if key not in seen_windows:
        rows.append({
            "start": float(start),
            "end": float(end),
            "center": float(transition_time),
            "target": 1,
            "label": "Change",
        })
        seen_windows.add(key)


# ------------------------------------------------------------
# B. Negative windows: stable speech only.
# ------------------------------------------------------------
start = annotation_start

while start + WINDOW_SECONDS <= evaluation_end:
    end = start + WINDOW_SECONDS
    key = (round(start, 3), round(end, 3))

    transitions_inside = transitions_df[
        (transitions_df["time"] >= start)
        & (transitions_df["time"] < end)
    ]

    # Exclude any negative window that contains a transition.
    if len(transitions_inside) == 0 and key not in seen_windows:
        if is_stable_single_speaker(start, end):
            rows.append({
                "start": float(start),
                "end": float(end),
                "center": float((start + end) / 2),
                "target": 0,
                "label": "No-change",
            })
            seen_windows.add(key)

    start += STRIDE_SECONDS


# ------------------------------------------------------------
# C. Save and validate the evaluation manifest.
# ------------------------------------------------------------
eval_df = pd.DataFrame(rows)

if eval_df.empty or eval_df["target"].nunique() < 2:
    raise ValueError(
        "Evaluation manifest needs both Change and No-change examples."
    )

eval_df = eval_df.sort_values("start").reset_index(drop=True)

eval_csv = os.path.join(
    OUT_DIR, "ES2002a_evaluation_manifest.csv"
)
eval_df.to_csv(eval_csv, index=False)

print("Annotated span:", annotation_start, "to", annotation_end)
print("Candidate transitions:", len(transitions_df))
print("Positive transitions excluded at boundaries:", excluded_positive_boundary)
print("Positive windows excluded for multiple transitions:", excluded_positive_multiple)
print("Evaluation windows:", len(eval_df))
print("Evaluation labels:", eval_df["label"].value_counts().to_dict())
print("Saved evaluation manifest:", eval_csv)


# ------------------------------------------------------------
# 7. Load WavLM feature extractor and model architecture
# ------------------------------------------------------------
extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
encoder = WavLMModel.from_pretrained(
    MODEL_NAME,
    use_safetensors=True,
)

class WavLMSpeakerChange(nn.Module):
    def __init__(self, pretrained_encoder):
        super().__init__()
        self.encoder = pretrained_encoder
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, input_values, attention_mask):
        outputs = self.encoder(
            input_values=input_values,
            attention_mask=attention_mask,
        )

        hidden = outputs.last_hidden_state
        mask = attention_mask[
            :, ::self.encoder.config.conv_stride[0]
        ]
        mask = mask[:, :hidden.shape[1]].unsqueeze(-1).to(hidden.dtype)

        pooled = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        return self.classifier(self.dropout(pooled)).squeeze(-1)

model = WavLMSpeakerChange(encoder).to(device)

state = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=True,
)
model.load_state_dict(state)
model.eval()

print("Loaded fine-tuned checkpoint:", CHECKPOINT)

# ------------------------------------------------------------
# 8. Dataset and predictions
# ------------------------------------------------------------
class EvaluationDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        start = int(round(row["start"] * SAMPLE_RATE))
        end = int(round(row["end"] * SAMPLE_RATE))
        clip = audio[start:end]

        expected = int(WINDOW_SECONDS * SAMPLE_RATE)
        if len(clip) < expected:
            clip = np.pad(clip, (0, expected - len(clip)))
        else:
            clip = clip[:expected]

        inputs = extractor(
            clip,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            max_length=expected,
            truncation=True,
            return_attention_mask=True,
        )

        return (
            inputs["input_values"].squeeze(0),
            inputs["attention_mask"].squeeze(0),
            int(row["target"]),
        )

loader = DataLoader(
    EvaluationDataset(eval_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
)

all_targets = []
all_probs = []

with torch.no_grad():
    for values, masks, targets in loader:
        logits = model(
            values.to(device),
            masks.to(device),
        )
        probabilities = torch.sigmoid(logits).cpu().numpy()

        all_probs.extend(probabilities.tolist())
        all_targets.extend(targets.numpy().tolist())

y_true = np.asarray(all_targets, dtype=int)
y_prob = np.asarray(all_probs)
y_pred = (y_prob >= 0.5).astype(int)

# ------------------------------------------------------------
# 9. Report metrics and save predictions
# ------------------------------------------------------------
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

metrics = {
    "meeting": MEETING,
    "samples": int(len(y_true)),
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "precision": float(precision_score(y_true, y_pred, zero_division=0)),
    "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    "confusion_matrix_labels": ["No-change", "Change"],
    "confusion_matrix": cm.tolist(),
    "threshold": 0.5,
    "note": (
        "Labels are approximate labels derived from word-level annotations; "
        "overlapping speech and annotation imperfections may affect results."
    ),
}

eval_df["change_probability"] = y_prob
eval_df["predicted"] = np.where(y_pred == 1, "Change", "No-change")
eval_df.to_csv(
    os.path.join(OUT_DIR, "ES2002a_predictions.csv"),
    index=False,
)

with open(os.path.join(OUT_DIR, "ES2002a_metrics.json"), "w") as f:
    import json
    json.dump(metrics, f, indent=2)

print("\nCross-meeting evaluation metrics:")
print(json.dumps(metrics, indent=2))
print("\nClassification report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=["No-change", "Change"],
    zero_division=0,
))
print("Saved results in:", OUT_DIR)

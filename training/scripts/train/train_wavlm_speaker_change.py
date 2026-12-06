import os
import json
import random
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import AutoFeatureExtractor, WavLMModel

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------
from pathlib import Path

BASE = str(Path(__file__).resolve().parents[3])
CSV_PATH = os.path.join(
    BASE, "outputs", "ES2002b_speaker_change_training_v2.csv"
)
OUT_DIR = os.path.join(BASE, "wavlm_training_outputs")
MODEL_NAME = "microsoft/wavlm-base-plus"

os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
SAMPLE_RATE = 16000
WINDOW_SECONDS = 2.0
BATCH_SIZE = 2
EPOCHS = 5
LEARNING_RATE = 1e-5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Apple Silicon uses MPS when available.
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Device:", device)
print("Loading pretrained WavLM:", MODEL_NAME)

# ------------------------------------------------------------
# 2. Load pretrained encoder and feature extractor
# ------------------------------------------------------------
extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
encoder = WavLMModel.from_pretrained(
    MODEL_NAME,
    use_safetensors=True
)

# ------------------------------------------------------------
# 3. Read audio and manifest
# ------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
df = df[df["label"].isin(["Change", "No-change"])].copy()
df["target"] = (df["label"] == "Change").astype(int)
df["block"] = (df["start"] // 20).astype(int)

audio_path = df["audio_path"].iloc[0]
audio_np, sr = sf.read(audio_path, dtype="float32")

if audio_np.ndim == 2:
    audio_np = audio_np.mean(axis=1)

if sr != SAMPLE_RATE:
    raise ValueError(f"Expected 16000 Hz, got {sr} Hz")

audio = torch.from_numpy(audio_np.copy())

print("Audio duration:", round(len(audio) / sr, 2), "seconds")
print("Windows:", len(df))
print("Labels:", df["label"].value_counts().to_dict())

# ------------------------------------------------------------
# 4. Split into time blocks to reduce neighboring-window leakage
# ------------------------------------------------------------
blocks = sorted(df["block"].unique().tolist())
random.shuffle(blocks)

n_train = max(1, int(0.70 * len(blocks)))
n_val = int(0.15 * len(blocks))

train_blocks = set(blocks[:n_train])
val_blocks = set(blocks[n_train:n_train + n_val])
test_blocks = set(blocks[n_train + n_val:])

train_df = df[df["block"].isin(train_blocks)].copy()
val_df = df[df["block"].isin(val_blocks)].copy()
test_df = df[df["block"].isin(test_blocks)].copy()

for name, part in [
    ("Train", train_df), ("Validation", val_df), ("Test", test_df)
]:
    print(name, len(part), part["label"].value_counts().to_dict())

if min(len(train_df), len(val_df), len(test_df)) == 0:
    raise ValueError("Empty data split. More data or revised split needed.")

if train_df["target"].nunique() < 2:
    raise ValueError("Training split needs both Change and No-change examples.")

# ------------------------------------------------------------
# 5. Dataset: extract raw 2-second waveform windows
# ------------------------------------------------------------
class AudioDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        start = int(round(row["start"] * SAMPLE_RATE))
        end = int(round(row["end"] * SAMPLE_RATE))

        clip = audio[start:end].numpy().copy()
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
            torch.tensor(float(row["target"])),
        )

train_loader = DataLoader(
    AudioDataset(train_df), batch_size=BATCH_SIZE, shuffle=True
)
val_loader = DataLoader(
    AudioDataset(val_df), batch_size=BATCH_SIZE, shuffle=False
)
test_loader = DataLoader(
    AudioDataset(test_df), batch_size=BATCH_SIZE, shuffle=False
)

# ------------------------------------------------------------
# 6. Fine-tuning model
# ------------------------------------------------------------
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

        # Mean-pool contextual representations over time.
        hidden = outputs.last_hidden_state
        mask = attention_mask[:, ::self.encoder.config.conv_stride[0]]
        mask = mask[:, :hidden.shape[1]].unsqueeze(-1).to(hidden.dtype)

        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.classifier(self.dropout(pooled)).squeeze(-1)

model = WavLMSpeakerChange(encoder).to(device)

positive = int(train_df["target"].sum())
negative = len(train_df) - positive

if positive == 0:
    raise ValueError("No positive Change examples in training split.")

pos_weight = torch.tensor(
    [negative / positive], dtype=torch.float32, device=device
)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# ------------------------------------------------------------
# 7. Evaluation
# ------------------------------------------------------------
def evaluate(loader):
    model.eval()
    losses, targets_all, preds_all = [], [], []

    with torch.no_grad():
        for values, masks, targets in loader:
            values = values.to(device)
            masks = masks.to(device)
            targets = targets.to(device)

            logits = model(values, masks)
            losses.append(criterion(logits, targets).item())
            preds_all.extend((torch.sigmoid(logits) >= 0.5).int().cpu().tolist())
            targets_all.extend(targets.int().cpu().tolist())

    y = np.asarray(targets_all)
    p = np.asarray(preds_all)

    tp = int(((p == 1) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "loss": float(np.mean(losses)) if losses else None,
        "accuracy": float((tp + tn) / max(len(y), 1)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "samples": int(len(y)),
    }

# ------------------------------------------------------------
# 8. Training loop with best validation checkpoint
# ------------------------------------------------------------
best_val_loss = float("inf")
best_path = os.path.join(OUT_DIR, "best_wavlm_speaker_change.pt")
history = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss, seen = 0.0, 0

    for values, masks, targets in train_loader:
        values = values.to(device)
        masks = masks.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(values, masks)
        loss = criterion(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_loss += loss.item() * len(targets)
        seen += len(targets)

    train_loss = running_loss / max(seen, 1)
    val_metrics = evaluate(val_loader)

    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        **{f"val_{k}": v for k, v in val_metrics.items()},
    }
    history.append(row)

    print(
        f"Epoch {epoch}/{EPOCHS} | train_loss={train_loss:.4f} "
        f"| val_loss={val_metrics['loss']:.4f} "
        f"| val_F1={val_metrics['f1']:.3f}"
    )

    if val_metrics["loss"] is not None and val_metrics["loss"] < best_val_loss:
        best_val_loss = val_metrics["loss"]
        torch.save(model.state_dict(), best_path)

# ------------------------------------------------------------
# 9. Final test evaluation and outputs
# ------------------------------------------------------------
model.load_state_dict(torch.load(best_path, map_location=device))
test_metrics = evaluate(test_loader)

pd.DataFrame(history).to_csv(
    os.path.join(OUT_DIR, "training_history.csv"), index=False
)

with open(os.path.join(OUT_DIR, "test_metrics.json"), "w") as f:
    json.dump(test_metrics, f, indent=2)

for name, part in [
    ("train", train_df), ("validation", val_df), ("test", test_df)
]:
    part.to_csv(os.path.join(OUT_DIR, f"{name}_manifest.csv"), index=False)

print("\nTest metrics:")
print(json.dumps(test_metrics, indent=2))
print("\nSaved best model:", best_path)
print("Saved outputs in:", OUT_DIR)

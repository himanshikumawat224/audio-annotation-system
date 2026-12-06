from pathlib import Path
import copy
import json

import numpy as np
import pandas as pd
import soundfile as sf
import torch

torch._dynamo.disable()  # Work around optional Dynamo lazy-import issue
import torch.nn as nn

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from speechbrain.inference.speaker import EncoderClassifier


# ============================================================
# 1. Paths and training settings
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[3]

BASE_DIR = Path.home() / "Documents/CDAC INTERNSHIP"
TRAIN_CSV = PROJECT_DIR / "outputs/ecapa_training_data/train_manifest.csv"
EVAL_CSV = PROJECT_DIR / "outputs/ecapa_training_data/eval_manifest.csv"

PRETRAINED_MODEL_DIR = PROJECT_DIR / "models/speechbrain_ecapa_model"
OUTPUT_DIR = PROJECT_DIR / "models"
CHECKPOINT_PATH = OUTPUT_DIR / "ecapa_ami_finetuned.pt"
METRICS_PATH = OUTPUT_DIR / "ecapa_ami_finetuning_metrics.json"

SAMPLE_RATE = 16000
BATCH_SIZE = 1
EPOCHS = 5
EMBEDDING_LR = 1e-5
CLASSIFIER_LR = 1e-3
VALIDATION_FRACTION = 0.20
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cpu")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Load the manifests
# ============================================================

train_df = pd.read_csv(TRAIN_CSV)
eval_df = pd.read_csv(EVAL_CSV)

required_columns = {
    "audio_path", "start", "end", "speaker", "region_id"
}

for name, df in [("training", train_df), ("evaluation", eval_df)]:
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"{name} manifest is missing columns: {missing}")

speakers = sorted(train_df["speaker"].astype(str).unique())
speaker_to_id = {speaker: i for i, speaker in enumerate(speakers)}

if len(speakers) != 4:
    raise ValueError(
        f"Expected four training speakers, found: {speakers}"
    )

unknown_eval_speakers = (
    set(eval_df["speaker"].astype(str)) - set(speakers)
)
if unknown_eval_speakers:
    raise ValueError(
        f"Evaluation has unknown speakers: {unknown_eval_speakers}"
    )

print("Training windows:", len(train_df))
print("Evaluation windows:", len(eval_df))
print("Speaker mapping:", speaker_to_id)


# ============================================================
# 3. Split training data by region, not by individual window
# ============================================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=VALIDATION_FRACTION,
    random_state=SEED,
)

train_indices, val_indices = next(
    splitter.split(
        train_df,
        groups=train_df["region_id"].astype(str),
    )
)

fit_df = train_df.iloc[train_indices].reset_index(drop=True)
val_df = train_df.iloc[val_indices].reset_index(drop=True)

if set(fit_df["region_id"].astype(str)) & set(
    val_df["region_id"].astype(str)
):
    raise RuntimeError("Region leakage detected between train and validation.")

print("Training split:", len(fit_df))
print("Validation split:", len(val_df))
print("Training speaker counts:")
print(fit_df["speaker"].value_counts().to_dict())
print("Validation speaker counts:")
print(val_df["speaker"].value_counts().to_dict())


# ============================================================
# 4. Load the pretrained ECAPA-TDNN model
# ============================================================

encoder = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir=str(PRETRAINED_MODEL_DIR),
    run_opts={"device": str(DEVICE)},
)

# Fine-tune the embedding network.
for parameter in encoder.mods.embedding_model.parameters():
    parameter.requires_grad_(True)

# Do not use the original VoxCeleb identity classifier.
# Create a fresh classifier for the four AMI speakers.
embedding_size = 192
classifier = nn.Linear(embedding_size, len(speakers)).to(DEVICE)

# Feature extraction and normalization remain in evaluation mode.
encoder.eval()


# ============================================================
# 5. Audio loading and batch preparation
# ============================================================

audio_cache = {}


def load_audio_window(row):
    path = str(row["audio_path"])

    if path not in audio_cache:
        audio_cache[path] = sf.info(path).samplerate

    sr = audio_cache[path]
    if sr != SAMPLE_RATE:
        raise ValueError(
            f"{path} has sample rate {sr}, expected {SAMPLE_RATE}."
        )

    start = max(0, int(round(float(row["start"]) * sr)))
    end = int(round(float(row["end"]) * sr))

    if end <= start:
        raise ValueError(f"Invalid window: {row['start']}–{row['end']}")

    audio, actual_sr = sf.read(
        path,
        start=start,
        frames=end - start,
        dtype="float32",
    )

    if actual_sr != SAMPLE_RATE:
        raise ValueError(f"Unexpected sample rate for {path}")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if len(audio) == 0:
        raise ValueError(f"Empty audio window: {path}, {start}, {end}")

    return audio


def make_batch(df, indices):
    audio_list = []
    labels = []

    for index in indices:
        row = df.iloc[index]
        audio_list.append(load_audio_window(row))
        labels.append(speaker_to_id[str(row["speaker"])])

    lengths_samples = [len(audio) for audio in audio_list]
    max_length = max(lengths_samples)

    waveforms = np.zeros(
        (len(audio_list), max_length),
        dtype=np.float32,
    )

    for i, audio in enumerate(audio_list):
        waveforms[i, :len(audio)] = audio

    waveforms = torch.from_numpy(waveforms).to(DEVICE)

    # Relative lengths tell SpeechBrain which samples are padding.
    relative_lengths = torch.tensor(
        [length / max_length for length in lengths_samples],
        dtype=torch.float32,
        device=DEVICE,
    )

    labels = torch.tensor(labels, dtype=torch.long, device=DEVICE)

    return waveforms, relative_lengths, labels


# ============================================================
# 6. Differentiable embedding extraction
# ============================================================

def get_embeddings(waveforms, relative_lengths):
    features = encoder.mods.compute_features(waveforms)
    features = encoder.mods.mean_var_norm(features, relative_lengths)

    embeddings = encoder.mods.embedding_model(
        features, relative_lengths
    )

    embeddings = encoder.mods.mean_var_norm_emb(
        embeddings, relative_lengths
    )

    # Expected shape before squeeze: batch x 1 x 192
    return embeddings.squeeze(1)


# ============================================================
# 7. Training and evaluation helpers
# ============================================================

def batches(df, batch_size, shuffle=False):
    indices = np.arange(len(df))

    if shuffle:
        np.random.shuffle(indices)

    # Avoid a final batch of one example, which can break
    # ECAPA batch normalization during training.
    if len(indices) > batch_size and len(indices) % batch_size == 1:
        split_at = len(indices) - batch_size
        yield indices[:split_at]
        yield indices[split_at:]
        return

    for start in range(0, len(indices), batch_size):
        yield indices[start:start + batch_size]


def get_class_weights(df):
    counts = (
        df["speaker"].astype(str)
        .map(speaker_to_id)
        .value_counts()
        .reindex(range(len(speakers)), fill_value=0)
        .to_numpy()
    )

    if np.any(counts == 0):
        raise ValueError(
            "A speaker is absent from the training split. "
            "Adjust the region-based split before training."
        )

    weights = len(df) / (len(speakers) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


criterion = nn.CrossEntropyLoss(weight=get_class_weights(fit_df))

optimizer = torch.optim.AdamW(
    [
        {
            "params": encoder.mods.embedding_model.parameters(),
            "lr": EMBEDDING_LR,
        },
        {
            "params": classifier.parameters(),
            "lr": CLASSIFIER_LR,
        },
    ],
    weight_decay=1e-4,
)


def run_evaluation(df):
    encoder.mods.embedding_model.eval()
    classifier.eval()

    all_true = []
    all_pred = []
    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for indices in batches(df, BATCH_SIZE):
            waveforms, lengths, labels = make_batch(df, indices)

            embeddings = get_embeddings(waveforms, lengths)
            logits = classifier(embeddings)
            loss = criterion(logits, labels)

            predictions = logits.argmax(dim=1)

            total_loss += loss.item() * len(indices)
            total_examples += len(indices)

            all_true.extend(labels.cpu().tolist())
            all_pred.extend(predictions.cpu().tolist())

    return {
        "loss": total_loss / max(total_examples, 1),
        "accuracy": accuracy_score(all_true, all_pred),
        "macro_f1": f1_score(
            all_true,
            all_pred,
            labels=list(range(len(speakers))),
            average="macro",
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            all_true,
            all_pred,
            labels=list(range(len(speakers))),
        ).tolist(),
        "true": all_true,
        "pred": all_pred,
    }


# ============================================================
# 8. Fine-tune ECAPA and select the best validation checkpoint
# ============================================================

best_val_f1 = -1.0
best_embedding_state = None
best_classifier_state = None
history = []

for epoch in range(1, EPOCHS + 1):
    encoder.mods.embedding_model.train()

    # Keep BatchNorm layers in evaluation mode.
    # Gradients can still update the trainable ECAPA parameters.
    for module in encoder.mods.embedding_model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    classifier.train()

    total_loss = 0.0
    total_examples = 0

    for indices in batches(fit_df, BATCH_SIZE, shuffle=True):
        waveforms, lengths, labels = make_batch(fit_df, indices)

        optimizer.zero_grad(set_to_none=True)

        embeddings = get_embeddings(waveforms, lengths)
        logits = classifier(embeddings)
        loss = criterion(logits, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            encoder.mods.embedding_model.parameters(), max_norm=3.0
        )
        torch.nn.utils.clip_grad_norm_(
            classifier.parameters(), max_norm=3.0
        )

        optimizer.step()

        total_loss += loss.item() * len(indices)
        total_examples += len(indices)

    train_loss = total_loss / max(total_examples, 1)
    validation = run_evaluation(val_df)

    print(
        f"Epoch {epoch}/{EPOCHS} | "
        f"train loss={train_loss:.4f} | "
        f"val loss={validation['loss']:.4f} | "
        f"val accuracy={validation['accuracy']:.4f} | "
        f"val macro-F1={validation['macro_f1']:.4f}"
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": validation["loss"],
        "validation_accuracy": validation["accuracy"],
        "validation_macro_f1": validation["macro_f1"],
    })

    if validation["macro_f1"] > best_val_f1:
        best_val_f1 = validation["macro_f1"]

        best_embedding_state = copy.deepcopy(
            encoder.mods.embedding_model.state_dict()
        )
        best_classifier_state = copy.deepcopy(classifier.state_dict())

        torch.save(
            {
                "embedding_model_state_dict": best_embedding_state,
                "classifier_state_dict": best_classifier_state,
                "speaker_to_id": speaker_to_id,
                "embedding_size": embedding_size,
                "source_model": "speechbrain/spkrec-ecapa-voxceleb",
                "training_meeting": "ES2002b",
                "validation_split": "region-based",
                "sample_rate_hz": SAMPLE_RATE,
                "best_validation_macro_f1": best_val_f1,
                "epoch": epoch,
            },
            CHECKPOINT_PATH,
        )
        print("Saved best checkpoint:", CHECKPOINT_PATH)


# ============================================================
# 9. Evaluate the selected checkpoint on held-out ES2002a
# ============================================================

if best_embedding_state is None:
    raise RuntimeError("Training did not produce a checkpoint.")

encoder.mods.embedding_model.load_state_dict(best_embedding_state)
classifier.load_state_dict(best_classifier_state)

heldout = run_evaluation(eval_df)

metrics = {
    "source_model": "speechbrain/spkrec-ecapa-voxceleb",
    "training_meeting": "ES2002b",
    "validation_method": "GroupShuffleSplit by region_id",
    "evaluation_meeting": "ES2002a",
    "same_speakers_across_meetings": True,
    "speaker_to_id": speaker_to_id,
    "history": history,
    "heldout_ES2002a": {
        "loss": heldout["loss"],
        "accuracy": heldout["accuracy"],
        "macro_f1": heldout["macro_f1"],
        "confusion_matrix": heldout["confusion_matrix"],
    },
    "note": (
        "Closed-set four-speaker classification. ES2002a contains "
        "the same four identities as ES2002b; this is not unseen-speaker "
        "generalization or a direct diarization metric."
    ),
}

METRICS_PATH.write_text(json.dumps(metrics, indent=2))

print("\nTraining complete.")
print("Checkpoint:", CHECKPOINT_PATH)
print("Metrics:", METRICS_PATH)
print("ES2002a accuracy:", round(heldout["accuracy"], 4))
print("ES2002a macro-F1:", round(heldout["macro_f1"], 4))
print("ES2002a confusion matrix:")
print(np.array(heldout["confusion_matrix"]))

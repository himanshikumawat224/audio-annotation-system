"""
ECAPA speaker-representation fine-tuning using human-verified diarization JSON.

Only windows dominated by one speaker are used for closed-set classification.
Windows containing overlapping speakers are skipped because a single-label
softmax target would be incorrect for simultaneous speech.
"""

import sys
import argparse
import copy
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch._dynamo
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from speechbrain.inference.speaker import EncoderClassifier

# Workaround for SpeechBrain LazyModule triggering optional k2 imports
# during PyTorch optimizer initialization.

from speechbrain.utils.importutils import LazyModule

_original_lazy_getattr = LazyModule.__getattr__

def _safe_lazy_getattr(self, name):
    if name == "__file__":
        return None
    return _original_lazy_getattr(self, name)

LazyModule.__getattr__ = _safe_lazy_getattr

SR, WIN, STEP, MIN_SEG, BLOCK = 16000, 2.0, 1.0, 1.0, 20.0
MODEL = "speechbrain/spkrec-ecapa-voxceleb"
MIN_DOMINANCE = 0.90


def ask_existing_file(prompt):
    while True:
        p = Path(input(prompt).strip().strip('"').strip("'")).expanduser()
        if p.is_file():
            return p.resolve()
        print(f"File not found: {p}")


def load_audio(path):
    import soundfile as sf
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
    except Exception:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le",
             "-ac", "1", "-ar", str(SR), "pipe:1"],
            capture_output=True, check=True
        )
        audio = np.frombuffer(result.stdout, dtype=np.float32).copy()
        sr = SR
    if sr != SR:
        import torchaudio
        wav = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
        audio = torchaudio.functional.resample(wav, sr, SR).squeeze(0).numpy()
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Audio is empty or contains invalid samples.")
    return audio


def load_segments(path, duration):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("Expected JSON with a segments list.")
    segs = []
    for x in data["segments"]:
        if not isinstance(x, dict) or not all(k in x for k in ("start", "end", "speaker")):
            continue
        try:
            s, e = float(x["start"]), float(x["end"])
        except (TypeError, ValueError):
            continue
        sp = str(x["speaker"]).strip()
        s, e = max(0.0, s), min(duration, e)
        if sp and np.isfinite(s) and np.isfinite(e) and e > s:
            segs.append((s, e, sp))
    if len(segs) < 2:
        raise ValueError("Need at least two valid speaker-labelled segments.")
    return segs, data


def speaker_at_time(t, segments):
    return {sp for s, e, sp in segments if s <= t < e}


def make_windows(segments, duration):
    rows, overlap_skipped = [], 0
    t = 0.0
    while t + WIN <= duration + 1e-6:
        mid = t + WIN/2
        # Determine speaker occupancy over the full window using temporal coverage.
        coverage = {}
        for s, e, sp in segments:
            amount = max(0.0, min(t+WIN, e)-max(t, s))
            if amount:
                coverage[sp] = coverage.get(sp, 0.0) + amount
        if coverage:
            ranked = sorted(coverage.items(), key=lambda z: z[1], reverse=True)
            top_sp, top_dur = ranked[0]
            second_dur = ranked[1][1] if len(ranked) > 1 else 0.0
            # Require a clear single-speaker majority; don't train on overlap.
            if top_dur/WIN >= MIN_DOMINANCE and second_dur/WIN <= (1-MIN_DOMINANCE):
                rows.append((t, t+WIN, top_sp, int(mid//BLOCK)))
            else:
                overlap_skipped += 1
        t += STEP
    return rows, overlap_skipped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("ecapa_frontend_training_outputs"))
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 2:
        raise ValueError("epochs must be positive and batch-size must be at least 2.")

    print("\n=== ECAPA Speaker Representation Fine-tuning ===")
    audio_path = ask_existing_file("Enter audio file path: ")
    annotations_path = ask_existing_file("Enter annotation JSON path: ")
    audio = load_audio(audio_path)
    duration = len(audio)/SR
    segments, annotation_data = load_segments(annotations_path, duration)
    rows, overlap_skipped = make_windows(segments, duration)
    if len(rows) < 8:
        raise ValueError(
            f"Only {len(rows)} clean single-speaker windows remain; "
            "need more verified speaker-labelled audio. Overlap/ambiguous windows skipped: "
            f"{overlap_skipped}."
        )
    speakers = sorted({r[2] for r in rows})
    if len(speakers) < 2:
        raise ValueError("At least two speakers must have clean training windows.")
    y = np.array([r[2] for r in rows])
    groups = np.array([r[3] for r in rows])
    if len(np.unique(groups)) < 4:
        raise ValueError("Need at least four 20-second blocks for grouped train/validation.")
    split = None
    for seed in range(100):
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                    random_state=42+seed).split(np.arange(len(rows)), y, groups))
        if set(y[tr]) == set(speakers) and set(y[va]) == set(speakers):
            split = (tr, va)
            break
    if split is None:
        raise ValueError(
            "Could not place every speaker in both train and validation using separate "
            "20-second blocks. Add more verified audio containing all speakers across time."
        )
    tr, va = split
    speaker_to_id = {s: i for i, s in enumerate(speakers)}
    device = torch.device("cuda" if torch.cuda.is_available() else
                          ("mps" if torch.backends.mps.is_available() else "cpu"))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    encoder = EncoderClassifier.from_hparams(
        source=MODEL, savedir=str(a.output_dir/"pretrained_cache"),
        run_opts={"device": str(device)}
    )
    embedding_model = encoder.mods.embedding_model
    for param in embedding_model.parameters():
        param.requires_grad_(True)
    classifier = nn.Linear(192, len(speakers)).to(device)
    encoder.eval()

    def batch(indices):
        clips, labels = [], []
        for i in indices:
            s, e, sp, _ = rows[int(i)]
            clips.append(audio[int(s*SR):int(e*SR)])
            labels.append(speaker_to_id[sp])
        max_len = max(len(c) for c in clips)
        arr = np.zeros((len(clips), max_len), dtype=np.float32)
        for j, c in enumerate(clips):
            arr[j, :len(c)] = c
        lengths = torch.tensor([len(c)/max_len for c in clips],
                               device=device, dtype=torch.float32)
        return (torch.from_numpy(arr).to(device), lengths,
                torch.tensor(labels, device=device, dtype=torch.long))

    def embed(w, lengths):
        features = encoder.mods.compute_features(w)
        features = encoder.mods.mean_var_norm(features, lengths)
        z = embedding_model(features, lengths)
        z = encoder.mods.mean_var_norm_emb(z)
        return z.squeeze(1)

    counts = np.array([sum(rows[i][2] == sp for i in tr) for sp in speakers])
    if np.any(counts == 0):
        raise ValueError("A speaker is missing from the training split.")
    weights = torch.tensor(len(tr)/(len(speakers)*counts),
                           device=device, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    import sys

    print("\n=== Searching for SpeechBrain k2 LazyModule ===")

    for module_name, module in list(sys.modules.items()):
       if module is None:
           continue

    module_vars = vars(module)

    if module_vars.get("target") == "speechbrain.integrations.k2_fsa":
        print("Found in sys.modules:", module_name)
        print("Module:", module)
        print("Module attributes:", list(module_vars.keys()))

    for attr_name, attr_value in module_vars.items():
        if (
            isinstance(attr_value, type(sys))
            and vars(attr_value).get("target") == "speechbrain.integrations.k2_fsa"
        ):
            print("Found as attribute:", module_name, attr_name)

    print("=== Search complete ===\n")
    
    optimizer = torch.optim.AdamW([
        {"params": embedding_model.parameters(), "lr": 1e-5},
        {"params": classifier.parameters(), "lr": 1e-3}
    ], weight_decay=1e-4)

    def batches(indices, shuffle=False):
        ids = np.array(indices).copy()
        if shuffle:
            np.random.shuffle(ids)
        for start in range(0, len(ids), a.batch_size):
            chunk = ids[start:start+a.batch_size]
            if len(chunk) >= 2:
                yield chunk
            elif len(ids) > 1:
                # Merge the final singleton into the previous chunk.
                previous = ids[max(0, start-a.batch_size):start]
                if len(previous):
                    yield np.concatenate([previous, chunk])

    def evaluate():
        embedding_model.eval()
        classifier.eval()
        truth, pred, losses = [], [], []
        with torch.no_grad():
            for ids in batches(va):
                w, lengths, target = batch(ids)
                logits = classifier(embed(w, lengths))
                losses.append(loss_fn(logits, target).item())
                truth.extend(target.cpu().tolist())
                pred.extend(logits.argmax(1).cpu().tolist())
        return {
            "loss": float(np.mean(losses)),
            "accuracy": float(accuracy_score(truth, pred)),
            "macro_f1": float(f1_score(truth, pred, labels=list(range(len(speakers))),
                                       average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(
                truth, pred, labels=list(range(len(speakers)))
            ).tolist()
        }

    best, history = -1.0, []
    ckpt = a.output_dir/"best_ecapa_frontend_finetuned.pt"
    for ep in range(1, a.epochs+1):
        embedding_model.train()
        for mod in embedding_model.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.eval()
        classifier.train()
        total = seen = 0
        for ids in batches(tr, shuffle=True):
            w, lengths, target = batch(ids)
            optimizer.zero_grad(set_to_none=True)
            logits = classifier(embed(w, lengths))
            loss = loss_fn(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(embedding_model.parameters(), 3.0)
            optimizer.step()
            total += loss.item()*len(ids)
            seen += len(ids)
        if not seen:
            raise RuntimeError("No training batches were created.")
        metrics = evaluate()
        history.append({"epoch": ep, "train_loss": total/seen,
                        **{"val_"+k: v for k, v in metrics.items()}})
        print(f"Epoch {ep}/{a.epochs}: train_loss={total/seen:.4f}, "
              f"val_loss={metrics['loss']:.4f}, val_macro_F1={metrics['macro_f1']:.4f}")
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            torch.save({
                "embedding_model_state_dict": copy.deepcopy(embedding_model.state_dict()),
                "classifier_state_dict": copy.deepcopy(classifier.state_dict()),
                "speaker_to_id": speaker_to_id, "embedding_size": 192,
                "source_model": MODEL, "training_audio": str(audio_path),
                "training_meeting": audio_path.stem, "sample_rate_hz": SR,
                "best_validation_macro_f1": best, "epoch": ep
            }, ckpt)

    report = {
        "source_model": MODEL, "audio_file": str(audio_path),
        "annotations_file": str(annotations_path),
        "annotation_type": "human_verified_speaker_diarization",
        "speaker_to_id": speaker_to_id, "total_clean_windows": len(rows),
        "overlap_or_ambiguous_windows_skipped": overlap_skipped,
        "train_windows": len(tr), "validation_windows": len(va),
        "validation_split": "20-second grouped time blocks",
        "history": history, "best_validation_macro_f1": best,
        "checkpoint": str(ckpt.resolve()),
        "note": "This is closed-set classification for the speakers in this recording. It does not by itself create a general open-set diarization model."
    }
    (a.output_dir/"training_metrics.json").write_text(json.dumps(report, indent=2))
    print("Saved checkpoint:", ckpt)
    print("Configure the speaker-representation inference task to load this checkpoint.")


if __name__ == "__main__":
    main()

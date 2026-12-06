
"""
WavLM speaker-change fine-tuning (one or many annotated recordings).
 
Usage
-----
    # one recording
    python finetune_speaker_change.py --audio a.webm --annotations a.json
 
    # several recordings (repeat the pair, or use a manifest)
    python finetune_speaker_change.py --audio a.wav --annotations a.json \
                                      --audio b.wav --annotations b.json
    python finetune_speaker_change.py --manifest recordings.json
 
    # no arguments: asks for the files interactively (as before)
 
manifest.json: [{"audio": "a.wav", "annotations": "a.json",
                 "annotated_end_sec": 186.5}, ...]   (annotated_end_sec optional)
 
What it does
------------
* Change = the set of active speakers changes while speech is active on both
  sides (overlap onset/offset and back-to-back hand-overs). With
  --bridge-gap-sec G > 0, a normal turn separated by a pause of at most G
  seconds also counts (see README note at the end of this file).
* Only the ANNOTATED part of each recording is used. Audio after the last
  annotated segment is never turned into "no change" training examples.
* Train/validation split is leakage-free: whole recordings are held out when
  there are 3 or more; otherwise 10 s time blocks are held out and every
  training window overlapping a held-out window is purged.
* The decision threshold is chosen on held-out data by EVENT-level F1 (decode
  -> match within 1 s), which is the metric that matters, and stored in the
  checkpoint together with the decoding settings. 03_speaker_change_detection.py
  reads everything from the checkpoint, so training and inference always agree.
"""
 
import argparse
import json
import random
from collections import Counter
from pathlib import Path
 
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
 
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
 
import speaker_change_core as core
 
 
# =========================================================
# CONFIGURATION
# =========================================================
 
GROUP_BLOCK_SEC = 10.0
RANDOM_SEED = 42
 
MIN_TRAIN_POSITIVES = 5
MIN_VAL_POSITIVES = 5
MIN_VAL_NEGATIVES = 5
MIN_VAL_EVENTS = 2          # real changes inside the held-out region
WEAK_VAL_EVENTS = 8         # below this the tuned threshold is only indicative
 
 
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
 
 
def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
 
 
# =========================================================
# INPUT FILES
# =========================================================
 
def ask_existing_file(prompt):
    while True:
        raw = input(prompt).strip().strip('"').strip("'")
        path = Path(raw).expanduser()
        if path.is_file():
            return path.resolve()
        print("File not found:", path)
 
 
def collect_inputs(args):
    """Returns a list of (audio_path, annotation_path, annotated_end_or_None)."""
 
    items = []
 
    if args.manifest:
        manifest = Path(args.manifest).expanduser().resolve()
        for entry in json.loads(manifest.read_text(encoding="utf-8-sig")):
            audio = (manifest.parent / entry["audio"]).resolve()
            ann = (manifest.parent / entry["annotations"]).resolve()
            items.append((audio, ann, entry.get("annotated_end_sec")))
 
    if args.audio or args.annotations:
        if len(args.audio) != len(args.annotations):
            raise ValueError("Give one --annotations file for every --audio file.")
        for a, n in zip(args.audio, args.annotations):
            items.append((Path(a).expanduser().resolve(),
                          Path(n).expanduser().resolve(), None))
 
    if not items:
        while True:
            audio = ask_existing_file("Enter audio file path: ")
            ann = ask_existing_file("Enter annotation JSON path: ")
            items.append((audio, ann, None))
            if input("Add another recording? [y/N]: ").strip().lower() != "y":
                break
 
    for audio, ann, _ in items:
        for p in (audio, ann):
            if not p.is_file():
                raise FileNotFoundError(p)
 
    return items
 
 
# =========================================================
# RECORDINGS
# =========================================================
 
class Recording:
    """One audio file plus everything derived from its annotations."""
 
    def __init__(self, index, audio_path, annotation_path, annotated_end,
                 step_sec, bridge_gap_sec):
 
        self.index = index
        self.name = audio_path.stem
        self.audio_path = audio_path
        self.annotation_path = annotation_path
 
        self.audio = core.load_audio(audio_path)
        self.duration = len(self.audio) / core.SAMPLE_RATE
 
        self.segments = core.load_segments(annotation_path, self.duration)
 
        # Everything after the last annotated segment has NO labels.
        auto_end = max(s[1] for s in self.segments)
        self.annotated_end = min(self.duration, float(annotated_end or auto_end))
 
        self.changes = [
            t for t in core.derive_activity_changes(
                self.segments, self.duration, bridge_gap_sec)
            if t <= self.annotated_end
        ]
 
        self.starts = core.window_starts(self.annotated_end, step_sec)
        self.labels = core.label_windows(self.starts, self.changes)
        self.blocks = ((self.starts + core.WINDOW_SEC / 2) // GROUP_BLOCK_SEC).astype(int)
 
    def summary(self):
        tail = self.duration - self.annotated_end
        print(f"\n[{self.index}] {self.name}")
        print(f"    duration {self.duration:.1f}s | annotated 0-{self.annotated_end:.1f}s"
              f" | speakers {sorted({s[2] for s in self.segments})}")
        print(f"    change points: {len(self.changes)}")
        if tail > 1.0:
            print(f"    NOTE: last {tail:.1f}s are unannotated and are excluded "
                  f"from training and validation.")
 
 
# =========================================================
# LEAKAGE-FREE SPLIT
# =========================================================
 
def contiguous_runs(values):
    values = sorted(values)
    runs, current = [], []
    for v in values:
        if current and v != current[-1] + 1:
            runs.append(current)
            current = []
        current.append(v)
    if current:
        runs.append(current)
    return runs
 
 
def build_split(recs, val_blocks):
    """
    val_blocks: {recording index: set of 10 s block ids held out}.
 
    Returns train rows, validation rows and validation "runs" (contiguous
    held-out stretches that are decoded into events). Training windows that
    overlap any held-out window in time are purged.
    """
 
    train, val, runs = [], [], []
 
    for rec in recs:
        held = val_blocks.get(rec.index, set())
        in_val = np.isin(rec.blocks, list(held)) if held else np.zeros(len(rec.blocks), bool)
 
        spans = []
 
        for block_run in contiguous_runs(held):
            idx = np.where(np.isin(rec.blocks, block_run))[0]
            if len(idx) == 0:
                continue
 
            starts = rec.starts[idx]
            centers = starts + core.WINDOW_SEC / 2
            truth = [t for t in rec.changes if centers.min() <= t <= centers.max()]
 
            runs.append({"rec": rec.index, "indices": idx, "starts": starts, "truth": truth})
            spans.append((starts.min(), starts.max() + core.WINDOW_SEC))
 
        for i in range(len(rec.starts)):
            if rec.labels[i] < 0:
                continue
 
            row = (rec.index, float(rec.starts[i]), int(rec.labels[i]))
 
            if in_val[i]:
                val.append(row)
                continue
 
            s, e = rec.starts[i], rec.starts[i] + core.WINDOW_SEC
            if any(s < b and e > a for a, b in spans):
                continue  # purged: overlaps held-out audio
 
            train.append(row)
 
    return train, val, runs
 
 
def split_ok(train, val, runs):
    y_tr = np.array([r[2] for r in train])
    y_va = np.array([r[2] for r in val])
 
    return (
        len(y_tr) > 0 and len(y_va) > 0
        and y_tr.sum() >= MIN_TRAIN_POSITIVES
        and (len(y_tr) - y_tr.sum()) >= MIN_VAL_NEGATIVES
        and y_va.sum() >= MIN_VAL_POSITIVES
        and (len(y_va) - y_va.sum()) >= MIN_VAL_NEGATIVES
        and sum(len(r["truth"]) for r in runs) >= MIN_VAL_EVENTS
    )
 
 
def choose_split(recs, mode, val_fraction, seed):
    n = len(recs)
 
    if mode == "auto":
        mode = "recordings" if n >= 3 else "blocks"
 
    rng = np.random.RandomState(seed)
    all_blocks = {r.index: sorted(set(r.blocks.tolist())) for r in recs}
 
    total_pos = sum(int((r.labels == 1).sum()) for r in recs)
    total_lab = sum(int((r.labels >= 0).sum()) for r in recs)
    base_ratio = total_pos / max(total_lab, 1)
 
    best, best_score = None, float("inf")
 
    if mode == "recordings":
        k = max(1, int(round(n * val_fraction)))
        trials = [set(rng.choice(n, size=k, replace=False).tolist()) for _ in range(300)]
        candidates = [{i: set(all_blocks[i]) for i in chosen} for chosen in trials]
    else:
        units = [(r.index, b) for r in recs for b in all_blocks[r.index]]
        k = max(1, int(round(len(units) * val_fraction)))
        candidates = []
        for _ in range(3000):
            chosen = rng.choice(len(units), size=k, replace=False)
            spec = {}
            for u in chosen:
                spec.setdefault(units[u][0], set()).add(units[u][1])
            candidates.append(spec)
 
    for spec in candidates:
        train, val, runs = build_split(recs, spec)
 
        if not split_ok(train, val, runs):
            continue
 
        val_pos = sum(r[2] for r in val)
        score = (abs(val_pos / len(val) - base_ratio)
                 + abs(len(val) / max(len(train) + len(val), 1) - val_fraction))
 
        if score < best_score:
            best, best_score = spec, score
 
    if best is None:
        raise ValueError(
            "Could not build a held-out set with enough positive and negative "
            "windows and real change events. Add more annotated audio, or lower "
            "--val-fraction."
        )
 
    train, val, runs = build_split(recs, best)
 
    return train, val, runs, mode, best
 
 
# =========================================================
# DATASET
# =========================================================
 
class WindowDataset(Dataset):
 
    def __init__(self, rows, recs, augment, seed):
        self.rows = rows
        self.recs = recs
        self.augment = augment
        self.rng = np.random.RandomState(seed)
 
    def __len__(self):
        return len(self.rows)
 
    def __getitem__(self, i):
        rec_index, start, label = self.rows[i]
        clip = core.cut_clip(self.recs[rec_index].audio, start)
 
        if len(clip) != int(round(core.WINDOW_SEC * core.SAMPLE_RATE)):
            raise ValueError("Incorrect clip length.")
 
        clip = np.asarray(clip, dtype=np.float32)
 
        if self.augment:
            clip = clip * 10 ** (self.rng.uniform(-6, 6) / 20)
 
            if self.rng.rand() < 0.3:
                snr_db = self.rng.uniform(15, 35)
                power = float(np.mean(clip ** 2)) + 1e-10
                clip = clip + self.rng.randn(len(clip)) * np.sqrt(power / 10 ** (snr_db / 10))
 
            clip = clip.astype(np.float32)
 
        return clip, float(label)
 
 
def make_collate(extractor):
    def collate(batch):
        clips, labels = zip(*batch)
        return (core.clips_to_tensor(extractor, clips),
                torch.tensor(labels, dtype=torch.float32))
    return collate
 
 
# =========================================================
# TRAINABLE LAYERS
# =========================================================
 
def configure_trainable_layers(model):
    for p in model.encoder.parameters():
        p.requires_grad = False
 
    layers = model.encoder.encoder.layers
    if len(layers) < 2:
        raise ValueError("WavLM encoder has fewer than two transformer layers.")
 
    for layer in layers[-2:]:
        for p in layer.parameters():
            p.requires_grad = True
 
    for p in model.encoder.feature_projection.parameters():
        p.requires_grad = True
 
    for p in model.classifier.parameters():
        p.requires_grad = True
 
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\nParameters: {total:,} total, {trainable:,} trainable")
 
 
# =========================================================
# WINDOW-LEVEL VALIDATION (used to pick the best epoch)
# =========================================================
 
def evaluate(model, loader, criterion, device):
    model.eval()
    losses, truths, probs = [], [], []
 
    with torch.no_grad():
        for values, targets in loader:
            logits = model(values.to(device))
            losses.append(criterion(logits, targets.to(device)).item())
            probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            truths.extend(targets.numpy().tolist())
 
    truths = np.asarray(truths, dtype=int)
    probs = np.asarray(probs, dtype=float)
    pred = (probs >= 0.5).astype(int)
 
    precision, recall, f1, _ = precision_recall_fscore_support(
        truths, pred, average="binary", zero_division=0)
 
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(truths, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(average_precision_score(truths, probs)),
        "confusion_matrix": confusion_matrix(truths, pred, labels=[0, 1]).tolist(),
    }
 
 
# =========================================================
# OUTPUT FOR ONE RECORDING
# =========================================================
 
def write_recording_predictions(rec, model, extractor, device, config, out_dir, ckpt_path):
    starts = core.window_starts(rec.duration, config["step_sec"])
    probs = core.predict_probabilities(model, extractor, rec.audio, starts, device)
 
    events = core.decode_events(starts, probs, config["threshold"], config["min_distance_sec"])
 
    predictions = [{
        "time_sec": round(e["time_sec"], 3),
        "label": "Possible speaker change",
        "change_probability": round(e["change_probability"], 4),
        "window_start_sec": round(float(starts[e["window_index"]]), 3),
        "window_end_sec": round(float(starts[e["window_index"]]) + core.WINDOW_SEC, 3),
    } for e in events]
 
    data = {
        "task": "speaker_change_detection",
        "audio_file": str(rec.audio_path),
        "model": core.MODEL_NAME,
        "checkpoint": str(ckpt_path),
        "annotated_end_sec": round(rec.annotated_end, 3),
        "threshold": config["threshold"],
        "min_distance_sec": config["min_distance_sec"],
        "step_sec": config["step_sec"],
        "window_sec": core.WINDOW_SEC,
        "note": ("Predictions include audio the model was trained on. Judge "
                 "quality only on held-out data (training_metrics.json) or on "
                 "recordings not used for training. Score only up to "
                 "annotated_end_sec."),
        "predictions": predictions,
        "probability_curve": {
            "first_center_sec": float(starts[0] + core.WINDOW_SEC / 2) if len(starts) else None,
            "step_sec": config["step_sec"],
            "probabilities": [round(float(p), 4) for p in probs],
        },
    }
 
    path = out_dir / f"{rec.name}_speaker_change_detection.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
 
    return path, len(predictions)
 
 
# =========================================================
# MAIN
# =========================================================
 
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio", action="append", default=[])
    parser.add_argument("--annotations", action="append", default=[])
    parser.add_argument("--manifest")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("wavlm_frontend_training_outputs"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=5,
                        help="stop after this many epochs without PR-AUC improvement")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--step-sec", type=float, default=core.DEFAULT_STEP_SEC)
    parser.add_argument("--head", choices=["split", "mean"], default="split")
    parser.add_argument("--bridge-gap-sec", type=float, default=0.0,
                        help="also count turns separated by a pause <= this (default 0)")
    parser.add_argument("--min-distance-sec", type=float, default=1.0,
                        help="minimum spacing between two decoded change events")
    parser.add_argument("--split", choices=["auto", "blocks", "recordings"], default="auto")
    parser.add_argument("--val-fraction", type=float, default=0.25)
    args = parser.parse_args()
 
    if args.epochs < 1 or args.batch_size < 1 or args.step_sec <= 0:
        raise ValueError("Epochs, batch size and step must be positive.")
    if not 0 < args.val_fraction < 0.6:
        raise ValueError("--val-fraction must be between 0 and 0.6.")
 
    set_seed(RANDOM_SEED)
 
    print("\n=== WAVLM SPEAKER-CHANGE FINE-TUNING ===")
 
    # ---------------- recordings ----------------
    print("\nLoading recordings...")
 
    recs = [
        Recording(i, a, n, end, args.step_sec, args.bridge_gap_sec)
        for i, (a, n, end) in enumerate(collect_inputs(args))
    ]
 
    for rec in recs:
        rec.summary()
        if not rec.changes:
            raise ValueError(f"{rec.name}: no speaker-change points found in the annotations.")
 
    labelled = [int((r.labels >= 0).sum()) for r in recs]
    positives = [int((r.labels == 1).sum()) for r in recs]
    print(f"\nLabelled windows: {sum(labelled)} "
          f"({sum(positives)} change / {sum(labelled) - sum(positives)} no-change)")
 
    # ---------------- split ----------------
    train_rows, val_rows, val_runs, split_mode, val_spec = choose_split(
        recs, args.split, args.val_fraction, RANDOM_SEED)
 
    y_train = np.array([r[2] for r in train_rows])
    y_val = np.array([r[2] for r in val_rows])
    val_events = sum(len(r["truth"]) for r in val_runs)
 
    print(f"\nSplit: {split_mode}")
    for idx, blocks in sorted(val_spec.items()):
        print(f"  held out from [{idx}] {recs[idx].name}: blocks {sorted(blocks)}")
    print(f"  train windows {len(y_train)} {dict(Counter(y_train.tolist()))}")
    print(f"  val windows   {len(y_val)} {dict(Counter(y_val.tolist()))}"
          f" | change events in held-out audio: {val_events}")
 
    warnings = []
    if val_events < WEAK_VAL_EVENTS:
        msg = (f"Only {val_events} change events are held out; the tuned "
               f"threshold and held-out F1 are indicative, not reliable. "
               f"Add more annotated recordings.")
        warnings.append(msg)
        print("  WARNING:", msg)
    if len(recs) == 1:
        warnings.append("Single recording: validation uses held-out time blocks "
                        "of the same recording, so it does not measure "
                        "generalisation to new recordings.")
 
    # ---------------- model ----------------
    device = pick_device()
    print("\nDevice:", device)
 
    extractor = core.load_extractor(core.MODEL_NAME)
    model = core.SpeakerChangeNet(core.load_encoder(core.MODEL_NAME), head=args.head)
    configure_trainable_layers(model)
    model = model.to(device)
 
    # ---------------- data ----------------
    collate = make_collate(extractor)
 
    counts = np.bincount(y_train, minlength=2)
    weights = torch.as_tensor([1.0 / counts[y] for y in y_train], dtype=torch.double)
    sampler = WeightedRandomSampler(weights, num_samples=len(y_train), replacement=True)
 
    train_loader = DataLoader(
        WindowDataset(train_rows, recs, True, RANDOM_SEED),
        batch_size=args.batch_size, sampler=sampler, num_workers=0, collate_fn=collate)
 
    val_loader = DataLoader(
        WindowDataset(val_rows, recs, False, RANDOM_SEED),
        batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
 
    criterion = nn.BCEWithLogitsLoss()
 
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for l in model.encoder.encoder.layers[-2:]
                        for p in l.parameters()], "lr": 1e-5},
            {"params": list(model.encoder.feature_projection.parameters()), "lr": 1e-5},
            {"params": list(model.classifier.parameters()), "lr": 1e-4},
        ],
        weight_decay=0.01,
    )
 
    # ---------------- checkpoint config ----------------
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / "best_wavlm_speaker_change.pt"
 
    config = {
        "model_name": core.MODEL_NAME,
        "head": args.head,
        "sample_rate": core.SAMPLE_RATE,
        "window_sec": core.WINDOW_SEC,
        "step_sec": float(args.step_sec),
        "threshold": 0.5,
        "threshold_tuned": False,
        "min_distance_sec": float(args.min_distance_sec),
        "match_tolerance_sec": core.MATCH_TOLERANCE_SEC,
        "positive_tolerance_sec": core.POSITIVE_TOLERANCE_SEC,
        "ignore_distance_sec": core.IGNORE_DISTANCE_SEC,
        "bridge_gap_sec": float(args.bridge_gap_sec),
        "training_recordings": [r.name for r in recs],
        "best_epoch": 0,
    }
 
    # ---------------- training loop ----------------
    print("\n=== TRAINING ===")
 
    best_ap, best_loss, best_epoch, best_state = -1.0, float("inf"), None, None
    stale = 0
    history = []
 
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, seen = 0.0, 0
 
        for values, targets in train_loader:
            values, targets = values.to(device), targets.to(device)
 
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(values), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
 
            total += loss.item() * len(targets)
            seen += len(targets)
 
        train_loss = total / max(seen, 1)
        m = evaluate(model, val_loader, criterion, device)
 
        history.append({"epoch": epoch, "train_loss": float(train_loss),
                        **{f"val_{k}": v for k, v in m.items()}})
 
        print(f"Epoch {epoch}/{args.epochs}  train loss {train_loss:.4f}  "
              f"val loss {m['loss']:.4f}  val PR-AUC {m['pr_auc']:.4f}  "
              f"val F1@0.5 {m['f1']:.4f}")
 
        improved = (m["pr_auc"] > best_ap + 1e-9
                    or (abs(m["pr_auc"] - best_ap) <= 1e-9 and m["loss"] < best_loss))
 
        if improved:
            best_ap, best_loss, best_epoch, stale = m["pr_auc"], m["loss"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            config["best_epoch"] = epoch
            core.save_checkpoint(ckpt_path, model, config)   # provisional
            print("  best so far - checkpoint saved")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"  no improvement for {args.patience} epochs - stopping early")
                break
 
    model.load_state_dict(best_state)
    model.eval()
 
    # ---------------- event-level threshold on held-out audio ----------------
    print("\n=== THRESHOLD SELECTION (event level, held-out audio) ===")
 
    tuning_runs = []
    for run in val_runs:
        rec = recs[run["rec"]]
        probs = core.predict_probabilities(model, extractor, rec.audio, run["starts"], device)
        tuning_runs.append({"starts": run["starts"], "probabilities": probs,
                            "truth": run["truth"]})
 
    threshold, sweep = core.tune_threshold(tuning_runs, args.min_distance_sec)
 
    if threshold is None:
        threshold = 0.5
        msg = ("No threshold produced a correctly localised event on held-out "
               "audio (event F1 = 0). The model has NOT demonstrated useful "
               "speaker-change detection; threshold left at 0.5.")
        warnings.append(msg)
        print("WARNING:", msg)
        chosen = next(s for s in sweep if abs(s["threshold"] - 0.5) < 1e-6)
    else:
        config["threshold_tuned"] = True
        chosen = next(s for s in sweep if abs(s["threshold"] - threshold) < 1e-6)
 
    config["threshold"] = float(threshold)
 
    print(f"Threshold {threshold:.2f}: held-out events TP {chosen['tp']} / FP {chosen['fp']} "
          f"/ FN {chosen['fn']}  precision {chosen['precision']:.3f}  "
          f"recall {chosen['recall']:.3f}  F1 {chosen['f1']:.3f}")
 
    core.save_checkpoint(ckpt_path, model, config)
 
    # ---------------- outputs ----------------
    print("\nWriting predictions for every recording...")
 
    pred_paths = []
    for rec in recs:
        path, n_events = write_recording_predictions(
            rec, model, extractor, device, config, args.output_dir, ckpt_path.resolve())
        pred_paths.append(str(path.resolve()))
        print(f"  {rec.name}: {n_events} change events -> {path.name}")
 
    final = evaluate(model, val_loader, criterion, device)
 
    report = {
        "task": "speaker_change_detection",
        "base_model": core.MODEL_NAME,
        "config": config,
        "recordings": [{
            "name": r.name,
            "audio_file": str(r.audio_path),
            "annotations_file": str(r.annotation_path),
            "duration_sec": round(r.duration, 3),
            "annotated_end_sec": round(r.annotated_end, 3),
            "change_points_sec": [round(t, 3) for t in r.changes],
        } for r in recs],
        "split": {
            "mode": split_mode,
            "held_out": {recs[i].name: sorted(int(b) for b in blocks)
                         for i, blocks in val_spec.items()},
            "block_sec": GROUP_BLOCK_SEC,
            "train_windows": len(y_train),
            "val_windows": len(y_val),
            "train_class_distribution": {str(k): int(v) for k, v in Counter(y_train.tolist()).items()},
            "val_class_distribution": {str(k): int(v) for k, v in Counter(y_val.tolist()).items()},
            "held_out_change_events": val_events,
        },
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_pr_auc": float(best_ap),
        "window_level_validation_at_best_epoch": final,
        "heldout_event_metrics_at_selected_threshold": {
            k: chosen[k] for k in ("threshold", "tp", "fp", "fn", "precision", "recall", "f1")},
        "threshold_sweep": sweep,
        "checkpoint": str(ckpt_path.resolve()),
        "prediction_files": pred_paths,
        "warnings": warnings,
        "note": ("The threshold was tuned on the same held-out audio that the "
                 "event metrics are computed on, so those metrics are "
                 "optimistic. Use a separate recording for a final test."),
    }
 
    metrics_path = args.output_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
 
    print("\n======================================")
    print("FINE-TUNING COMPLETED")
    print("======================================")
    print("Best epoch:", best_epoch, "| val PR-AUC:", round(best_ap, 4))
    print("Threshold:", round(threshold, 3), "| min event spacing:", args.min_distance_sec, "s")
    print("Checkpoint:", ckpt_path.resolve())
    print("Training metrics:", metrics_path.resolve())
 
 
if __name__ == "__main__":
    main()
 
 
# README note - what counts as a "speaker change"
# -----------------------------------------------
# With the default --bridge-gap-sec 0, A speaks, a short pause, then B speaks
# is NOT a change (speech end / speech start are excluded). Those ordinary
# turns are therefore trained as "no change". If you want them detected, train
# with e.g. --bridge-gap-sec 1.0 and evaluate against the same definition.

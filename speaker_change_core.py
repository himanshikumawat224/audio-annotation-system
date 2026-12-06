"""
Shared code for WavLM speaker-change detection.

Both finetune_speaker_change.py and 03_speaker_change_detection.py import this
module, so labelling, windowing, the model, the checkpoint format and the
event decoding are defined in exactly one place and cannot drift apart.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


# =========================================================
# CONSTANTS
# =========================================================

MODEL_NAME = "microsoft/wavlm-base-plus"
SAMPLE_RATE = 16000
WINDOW_SEC = 2.0
DEFAULT_STEP_SEC = 0.25

POSITIVE_TOLERANCE_SEC = 0.5   # window centre this close to a change => positive
IGNORE_DISTANCE_SEC = 1.0      # between the two distances => window unlabeled
MATCH_TOLERANCE_SEC = 1.0      # event matching tolerance used for evaluation

CHECKPOINT_FORMAT_VERSION = 2


# =========================================================
# AUDIO
# =========================================================

def load_audio(path):
    """Load any audio/video container as 16 kHz mono float32."""

    path = Path(path)
    audio = None

    try:
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        if sr != SAMPLE_RATE:
            import torchaudio

            audio = torchaudio.functional.resample(
                torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0),
                sr,
                SAMPLE_RATE,
            ).squeeze(0).numpy()

    except Exception:
        # .webm, .mp4, .m4a, ... or soundfile / torchaudio unavailable.
        result = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", str(path),
                "-vn", "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE),
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
        audio = np.frombuffer(result.stdout, dtype=np.float32).copy()

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)

    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Audio is empty or contains invalid samples: {path}")

    return audio


# =========================================================
# ANNOTATIONS -> CHANGE POINTS
# =========================================================

def load_segments(path, duration=None):
    """Read [(start, end, speaker)] from an annotation JSON file."""

    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))

    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError(f"{path}: expected a JSON object with a 'segments' list.")

    segments = []

    for item in data["segments"]:
        if not isinstance(item, dict) or "start" not in item or "end" not in item:
            continue

        speaker = item.get("speaker", item.get("speaker_id"))
        if speaker is None or not str(speaker).strip():
            continue

        try:
            start, end = float(item["start"]), float(item["end"])
        except (TypeError, ValueError):
            continue

        if not (np.isfinite(start) and np.isfinite(end)):
            continue

        start = max(0.0, start)
        if duration is not None:
            end = min(duration, end)

        if end > start:
            segments.append((start, end, str(speaker).strip()))

    if len(segments) < 2:
        raise ValueError(f"{path}: need at least two valid speaker-labelled segments.")

    if len({s[2] for s in segments}) < 2:
        raise ValueError(f"{path}: need at least two distinct speakers.")

    return segments


def derive_activity_changes(segments, duration=None, bridge_gap_sec=0.0):
    """
    Times at which the set of active speakers changes.

    Included:  A -> B (back to back), A -> A+B (overlap onset), A+B -> A.
    Excluded:  silence -> A (speech start), A -> silence (speech end).

    bridge_gap_sec = 0 reproduces that strict definition: a normal turn
    "A speaks, short pause, B speaks" is NOT a change.
    bridge_gap_sec > 0 additionally counts a change (placed in the middle of
    the pause) when the speaker set after a pause of at most that length
    differs from the speaker set before it.
    """

    events = {}

    for start, end, speaker in segments:
        events.setdefault(round(start, 4), []).append((speaker, 1))
        events.setdefault(round(end, 4), []).append((speaker, -1))

    active = {}
    changes = []
    last_set = frozenset()
    empty_since = None

    for timestamp in sorted(events):
        before = frozenset(s for s, c in active.items() if c > 0)

        for speaker, delta in events[timestamp]:
            active[speaker] = active.get(speaker, 0) + delta
            if active[speaker] <= 0:
                active.pop(speaker, None)

        after = frozenset(active)

        in_range = timestamp > 0 and (duration is None or timestamp < duration)

        if before and after and before != after and in_range:
            changes.append(float(timestamp))

        if before and not after:
            last_set, empty_since = before, timestamp

        elif not before and after:
            if (
                bridge_gap_sec > 0
                and empty_since is not None
                and 0 < timestamp - empty_since <= bridge_gap_sec
                and after != last_set
            ):
                changes.append(float((empty_since + timestamp) / 2.0))
            empty_since = None

    compact = []
    for t in sorted(changes):
        if not compact or t - compact[-1] > 0.05:
            compact.append(t)

    return compact


# =========================================================
# WINDOWS AND LABELS
# =========================================================

def window_starts(end_limit_sec, step_sec=DEFAULT_STEP_SEC, window_sec=WINDOW_SEC):
    """Start times of all complete windows that fit before end_limit_sec."""

    n = int(np.floor((end_limit_sec - window_sec) / step_sec + 1e-9)) + 1
    return np.arange(max(n, 0), dtype=np.float64) * step_sec


def label_windows(
    starts,
    changes,
    window_sec=WINDOW_SEC,
    positive_tol=POSITIVE_TOLERANCE_SEC,
    ignore_dist=IGNORE_DISTANCE_SEC,
):
    """1 = change near the window centre, 0 = clearly none, -1 = ambiguous."""

    centers = np.asarray(starts) + window_sec / 2.0

    if len(changes) == 0:
        return np.zeros(len(centers), dtype=int)

    distance = np.abs(centers[:, None] - np.asarray(changes)[None, :]).min(axis=1)

    labels = np.full(len(centers), -1, dtype=int)
    labels[distance <= positive_tol] = 1
    labels[distance > ignore_dist] = 0

    return labels


def cut_clip(audio, start_sec, window_sec=WINDOW_SEC):
    a = int(round(start_sec * SAMPLE_RATE))
    return audio[a:a + int(round(window_sec * SAMPLE_RATE))]


# =========================================================
# MODEL
# =========================================================

class SpeakerChangeNet(nn.Module):
    """
    WavLM encoder + binary head.

    head="split" (default): the 2 s window is centred on the candidate change,
        so the encoder frames of the first half describe the speakers before
        it and those of the second half the speakers after it. The head sees
        [left, right, |left - right|], which makes "did the speaker set change
        around the centre?" easy to learn.
    head="mean": mean-pool every frame, then a linear layer (the original head;
        it cannot tell where inside the window a change happens).
    """

    def __init__(self, encoder, head="split", dropout=0.3):
        super().__init__()

        if head not in ("split", "mean"):
            raise ValueError(f"Unknown head: {head}")

        self.encoder = encoder
        self.head = head
        hidden = encoder.config.hidden_size

        if head == "mean":
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(hidden, 1)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(hidden * 3, 256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, 1),
            )

    def forward(self, values):
        hidden = self.encoder(input_values=values).last_hidden_state

        if self.head == "mean":
            return self.classifier(self.dropout(hidden.mean(dim=1))).squeeze(-1)

        mid = hidden.shape[1] // 2
        left = hidden[:, :mid].mean(dim=1)
        right = hidden[:, mid:].mean(dim=1)

        features = torch.cat([left, right, (left - right).abs()], dim=-1)
        return self.classifier(features).squeeze(-1)


def load_encoder(model_name=MODEL_NAME):
    from transformers import WavLMModel

    # layerdrop=0 so training and inference run the same network.
    return WavLMModel.from_pretrained(
        model_name, use_safetensors=True, layerdrop=0.0
    )


def load_extractor(model_name=MODEL_NAME):
    from transformers import AutoFeatureExtractor

    return AutoFeatureExtractor.from_pretrained(model_name)


def clips_to_tensor(extractor, clips):
    """Identical feature extraction for training and inference."""

    n = int(round(WINDOW_SEC * SAMPLE_RATE))

    encoded = extractor(
        [np.asarray(c, dtype=np.float32) for c in clips],
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding="max_length",
        max_length=n,
        truncation=True,
    )

    return encoded["input_values"]


@torch.no_grad()
def predict_probabilities(model, extractor, audio, starts, device, batch_size=16):
    """Change probability for every window start in `starts`."""

    model.eval()
    out = []

    for i in range(0, len(starts), batch_size):
        clips = [cut_clip(audio, s) for s in starts[i:i + batch_size]]
        values = clips_to_tensor(extractor, clips).to(device)
        out.append(torch.sigmoid(model(values)).float().cpu().numpy())

    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


# =========================================================
# CHECKPOINT
# =========================================================

def save_checkpoint(path, model, config):
    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": config,
        },
        path,
    )


def load_checkpoint(path, device):
    """Returns (model, config). Accepts legacy raw state_dict checkpoints."""

    ckpt = torch.load(path, map_location="cpu", weights_only=True)

    if isinstance(ckpt, dict) and "state_dict" in ckpt and "config" in ckpt:
        state, config = ckpt["state_dict"], dict(ckpt["config"])
    else:
        # Legacy file: just weights of the old mean-pooling model.
        state = ckpt
        config = {
            "model_name": MODEL_NAME,
            "head": "mean",
            "step_sec": DEFAULT_STEP_SEC,
            "threshold": None,
            "min_distance_sec": 1.0,
            "legacy_checkpoint": True,
        }

    model = SpeakerChangeNet(
        load_encoder(config.get("model_name", MODEL_NAME)),
        head=config.get("head", "split"),
    )
    model.load_state_dict(state, strict=True)

    return model.to(device).eval(), config


# =========================================================
# EVENT DECODING AND EVALUATION
# =========================================================

def decode_events(starts, probabilities, threshold, min_distance_sec=1.0,
                  window_sec=WINDOW_SEC):
    """
    Turn a probability curve into discrete change events.

    1. Candidates are local maxima of the curve that reach `threshold`
       (a long run of high probabilities gives ONE candidate, at its top).
    2. The peak time is refined by parabolic interpolation.
    3. Non-maximum suppression: keep the strongest peaks, dropping any that
       lie closer than `min_distance_sec` to an already kept one.

    Returns a list of dicts sorted by time.
    """

    p = np.asarray(probabilities, dtype=float)
    starts = np.asarray(starts, dtype=float)

    if len(p) == 0:
        return []

    centers = starts + window_sec / 2.0
    step = float(np.median(np.diff(centers))) if len(centers) > 1 else 0.0

    candidates = []

    # Walk over runs of equal values so that a flat top counts as one peak
    # located in its middle.
    a = 0
    while a < len(p):
        b = a
        while b + 1 < len(p) and abs(p[b + 1] - p[a]) < 1e-9:
            b += 1

        left = p[a - 1] if a > 0 else -np.inf
        right = p[b + 1] if b < len(p) - 1 else -np.inf

        if p[a] >= threshold and p[a] > left and p[a] > right:
            i = (a + b) // 2
            time = (centers[a] + centers[b]) / 2.0

            if a == b and np.isfinite(left) and np.isfinite(right):
                denom = left - 2 * p[a] + right
                if denom < -1e-12:
                    offset = 0.5 * (left - right) / denom
                    time = centers[a] + float(np.clip(offset, -0.5, 0.5)) * step

            candidates.append((float(p[a]), float(time), i))

        a = b + 1

    kept = []

    for prob, time, i in sorted(candidates, key=lambda c: -c[0]):
        if all(abs(time - k["time_sec"]) >= min_distance_sec for k in kept):
            kept.append({
                "time_sec": time,
                "change_probability": prob,
                "window_index": i,
            })

    return sorted(kept, key=lambda k: k["time_sec"])


def match_events(predicted, truth, tolerance=MATCH_TOLERANCE_SEC):
    """One-to-one matching, closest pairs first. Returns metrics + pairs."""

    pairs = sorted(
        (abs(p - t), pi, ti)
        for pi, p in enumerate(predicted)
        for ti, t in enumerate(truth)
        if abs(p - t) <= tolerance
    )

    used_p, used_t, matches = set(), set(), []

    for error, pi, ti in pairs:
        if pi in used_p or ti in used_t:
            continue
        used_p.add(pi)
        used_t.add(ti)
        matches.append((pi, ti, error))

    tp = len(matches)
    fp = len(predicted) - tp
    fn = len(truth) - tp

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "matches": matches,
    }


def tune_threshold(runs, min_distance_sec=1.0, tolerance=MATCH_TOLERANCE_SEC,
                   grid=None, window_sec=WINDOW_SEC):
    """
    Pick the probability threshold that maximises EVENT-level F1.

    runs: list of dicts with "starts", "probabilities", "truth" (change times
    that lie inside the region the run covers). When several thresholds tie
    for the best F1, the middle of that range is returned (more robust than
    an arbitrary edge).
    """

    grid = np.round(np.arange(0.05, 0.951, 0.01), 4) if grid is None else grid
    sweep = []

    for threshold in grid:
        tp = fp = fn = 0

        for run in runs:
            events = decode_events(
                run["starts"], run["probabilities"], threshold,
                min_distance_sec, window_sec,
            )
            m = match_events([e["time_sec"] for e in events], run["truth"], tolerance)
            tp, fp, fn = tp + m["tp"], fp + m["fp"], fn + m["fn"]

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        sweep.append({
            "threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
        })

    best_f1 = max(s["f1"] for s in sweep)

    if best_f1 <= 0:
        return None, sweep

    best = [s for s in sweep if s["f1"] >= best_f1 - 1e-9]
    chosen = best[len(best) // 2]

    return float(chosen["threshold"]), sweep

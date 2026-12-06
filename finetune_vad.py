"""
Silero VAD fine-tuning runner using human-verified frontend diarization annotations.

Run from the Speech_diarization project root:
    python finetune_vad.py

The union of all speaker intervals is used as the speech target. Overlapping
speaker intervals are naturally merged for VAD because VAD is binary.
"""

from __future__ import annotations
import json
import os
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from omegaconf import OmegaConf



PROJECT_DIR = Path(__file__).resolve().parent
TUNING_DIR = PROJECT_DIR / "vendor" / "silero-vad" / "tuning"
TUNE_SCRIPT = TUNING_DIR / "tune.py"
BASE_CONFIG = TUNING_DIR / "config.yml"

SAMPLE_RATE = 16000
CLIP_SECONDS = 8
VALIDATION_FRACTION = 0.20
RANDOM_SEED = 42


def ask_existing_file(prompt: str) -> Path:
    while True:
        path = Path(input(prompt).strip().strip('"').strip("'")).expanduser()
        if path.is_file():
            return path.resolve()
        print(f"File not found: {path}")


def load_audio_16k_mono(audio_path: Path):
    """Decode common audio formats (including WebM) to mono float32 at 16 kHz."""
    try:
        import torchaudio
        waveform, sr = torchaudio.load(str(audio_path))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(
                waveform, orig_freq=sr, new_freq=SAMPLE_RATE
            )
        # Return 1-D numpy: len(audio) must mean number of samples.
        audio = waveform.squeeze(0).contiguous().float().cpu().numpy()
    except Exception as torchaudio_error:
        try:
            result = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(audio_path),
                 "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
                capture_output=True, check=True
            )
            audio = np.frombuffer(result.stdout, dtype=np.float32).copy()
        except Exception as ffmpeg_error:
            raise RuntimeError(
                f"Could not decode audio with torchaudio or FFmpeg.\n"
                f"torchaudio: {torchaudio_error}\nFFmpeg: {ffmpeg_error}"
            ) from ffmpeg_error
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Decoded audio is empty or is not mono.")
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite samples.")
    return audio.astype(np.float32, copy=False), SAMPLE_RATE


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
    return [(float(s), float(e)) for s, e in merged]


def load_diarization_json(json_path: Path, duration_sec: float):
    data = json.loads(json_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("Expected JSON object with a 'segments' list.")
    intervals = []
    skipped = 0
    for i, seg in enumerate(data["segments"]):
        if not isinstance(seg, dict) or "start" not in seg or "end" not in seg:
            skipped += 1
            continue
        try:
            s, e = float(seg["start"]), float(seg["end"])
        except (TypeError, ValueError):
            skipped += 1
            continue
        if not np.isfinite(s) or not np.isfinite(e) or e <= s:
            skipped += 1
            continue
        s, e = max(0.0, s), min(duration_sec, e)
        if e > s:
            intervals.append((s, e))
        else:
            skipped += 1
    if not intervals:
        raise ValueError(
            f"No valid intervals after clipping to audio duration {duration_sec:.3f}s. "
            "Check that JSON timestamps are in seconds and match this audio."
        )
    print(f"Read {len(intervals)} valid speaker intervals; skipped {skipped}.")
    return merge_intervals(intervals), data


def clip_speech_intervals(intervals, clip_start, clip_end):
    result = []
    for s, e in intervals:
        left, right = max(s, clip_start), min(e, clip_end)
        if right > left:
            result.append({"start": round(left-clip_start, 4),
                           "end": round(right-clip_start, 4)})
    return result


def create_clip_records(audio, intervals, run_dir):
    clips_dir = run_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    clip_samples = CLIP_SECONDS * SAMPLE_RATE
    records = []
    for i, start in enumerate(range(0, len(audio), clip_samples)):
        end = min(start + clip_samples, len(audio))
        clip_start, clip_end = start/SAMPLE_RATE, end/SAMPLE_RATE
        clip = audio[start:end]
        if len(clip) == 0:
            continue
        path = clips_dir / f"clip_{i:06d}.wav"
        sf.write(str(path), clip, SAMPLE_RATE, subtype="PCM_16")
        records.append({
            "audio_path": str(path.resolve()),
            "speech_ts": clip_speech_intervals(intervals, clip_start, clip_end)
        })
    if len(records) < 2:
        raise ValueError("Need at least two clips for train/validation.")
    print(f"Audio duration: {len(audio)/SAMPLE_RATE:.2f}s; clips: {len(records)}")
    return records


def frame_presence(record):
    info = sf.info(record["audio_path"])
    n = max(1, int(np.ceil(info.frames / 512)))
    labels = np.zeros(n, dtype=np.int8)
    for interval in record["speech_ts"]:
        left = max(0, int(interval["start"] * SAMPLE_RATE))
        right = min(info.frames, int(interval["end"] * SAMPLE_RATE))
        if right > left:
            labels[left//512:min(n, int(np.ceil(right/512)))] = 1
    return bool(labels.any()), bool((labels == 0).any())


def split_train_validation(records):
    rng = random.Random(RANDOM_SEED)
    speech, silence = [], []
    for r in records:
        has_speech, _ = frame_presence(r)
        (speech if has_speech else silence).append(r)
    rng.shuffle(speech)
    rng.shuffle(silence)
    train, val = [], []
    for group in (speech, silence):
        n_val = max(1, round(len(group)*VALIDATION_FRACTION)) if len(group) >= 2 else 0
        n_val = min(n_val, len(group)-1) if group else 0
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    if not val and len(train) >= 2:
        val.append(train.pop())
    if not train or not val:
        raise ValueError("Could not create non-empty train/validation sets.")
    val_flags = [frame_presence(r) for r in val]
    if not any(x[0] for x in val_flags) or not any(x[1] for x in val_flags):
        raise ValueError(
            "Validation set needs both speech and non-speech frames. "
            "Use more varied/longer human-verified audio."
        )
    return train, val


def generate_vad_predictions(
    model_path,
    audio,
    audio_path,
    output_dir,
    speech_threshold=0.6,
    silence_threshold=0.4,
    min_speech_duration=0.10,
    min_silence_duration=0.15
):
    """
    Run the fine-tuned Silero VAD model on the complete audio.

    Hysteresis:
        Start speech when probability >= speech_threshold.
        Continue speech until probability < silence_threshold.

    Post-processing:
        Remove very short speech regions.
        Merge speech regions separated by very short silences.
    """

    model = torch.jit.load(str(model_path), map_location="cpu")
    model.eval()

    if hasattr(model, "reset_states"):
        model.reset_states()

    window_size = 512
    sample_rate = SAMPLE_RATE
    frame_duration = window_size / sample_rate

    probabilities = []

    # Step 1: Get frame-level probabilities.
    with torch.no_grad():
        for start in range(0, len(audio), window_size):

            chunk = audio[start:start + window_size]

            if len(chunk) < window_size:
                chunk = np.pad(
                    chunk,
                    (0, window_size - len(chunk))
                )

            waveform = torch.tensor(
                chunk,
                dtype=torch.float32
            )

            probability = model(waveform, sample_rate)

            probability = float(
                torch.as_tensor(probability).reshape(-1)[-1].item()
            )

            probabilities.append(probability)

    # Step 2: Apply hysteresis to reduce rapid label switching.
    frame_labels = []
    in_speech = False

    for probability in probabilities:

        if not in_speech:
            if probability >= speech_threshold:
                in_speech = True
        else:
            if probability < silence_threshold:
                in_speech = False

        frame_labels.append("Speech" if in_speech else "No-speech")

    # Step 3: Convert frame labels into time intervals.
    segments = []

    for i, label in enumerate(frame_labels):

        start_time = i * frame_duration
        end_time = min(
            (i + 1) * frame_duration,
            len(audio) / sample_rate
        )

        if (
            segments
            and segments[-1]["label"] == label
        ):
            segments[-1]["end"] = end_time
        else:
            segments.append({
                "start": start_time,
                "end": end_time,
                "label": label
            })

    # Step 4: Remove very short speech regions.
    segments = [
        segment for segment in segments
        if not (
            segment["label"] == "Speech"
            and segment["end"] - segment["start"]
            < min_speech_duration
        )
    ]

    # Step 5: Merge speech regions separated by short silence.
    merged_segments = []

    for segment in segments:

        if (
            merged_segments
            and merged_segments[-1]["label"] == "Speech"
            and segment["label"] == "No-speech"
            and segment["end"] - segment["start"]
            < min_silence_duration
        ):
            # Temporarily retain the short silence.
            merged_segments.append(segment)

        elif (
            len(merged_segments) >= 2
            and merged_segments[-1]["label"] == "No-speech"
            and merged_segments[-1]["end"]
                - merged_segments[-1]["start"]
                < min_silence_duration
            and segment["label"] == "Speech"
            and merged_segments[-2]["label"] == "Speech"
        ):
            merged_segments[-2]["end"] = segment["end"]
            merged_segments.pop()

        else:
            merged_segments.append(segment)

    # Step 6: Save prediction JSON.
    output = {
        "task": "vad",
        "audio_file": str(audio_path),
        "model_checkpoint": str(model_path),
        "sample_rate": sample_rate,
        "speech_threshold": speech_threshold,
        "silence_threshold": silence_threshold,
        "min_speech_duration": min_speech_duration,
        "min_silence_duration": min_silence_duration,
        "segments": [
            {
                "start": round(s["start"], 4),
                "end": round(s["end"], 4),
                "label": s["label"]
            }
            for s in merged_segments
        ]
    }

    output_path = output_dir / "vad_predictions.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print("VAD prediction JSON saved:", output_path)

    return output_path

def main():
    print("\n=== Silero VAD fine-tuning (human-verified annotations) ===")
    if not TUNE_SCRIPT.is_file():
        raise FileNotFoundError(f"Silero tune.py not found: {TUNE_SCRIPT}")
    if not BASE_CONFIG.is_file():
        raise FileNotFoundError(f"Silero config.yml not found: {BASE_CONFIG}")

    audio_path = ask_existing_file("Enter audio file path: ")
    json_path = ask_existing_file("Enter annotation JSON path: ")
    audio, sr = load_audio_16k_mono(audio_path)
    duration = len(audio) / sr
    intervals, annotation_data = load_diarization_json(json_path, duration)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = PROJECT_DIR / "outputs" / "runs" / "vad" / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    records = create_clip_records(audio, intervals, run_dir)
    train, val = split_train_validation(records)

    train_path, val_path = run_dir/"train.feather", run_dir/"val.feather"
    pd.DataFrame(train, columns=["audio_path", "speech_ts"]).to_feather(train_path)
    pd.DataFrame(val, columns=["audio_path", "speech_ts"]).to_feather(val_path)

    config = OmegaConf.load(BASE_CONFIG)
    config.train_dataset_path = str(train_path.resolve())
    config.val_dataset_path = str(val_path.resolve())
    config.model_save_path = str((run_dir/"silero_vad_finetuned.jit").resolve())
    OmegaConf.save(config, run_dir/"config.yml")

    metadata = {
        "task": "vad",
        "audio_path": str(audio_path),
        "annotation_json_path": str(json_path),
        "annotation_audio_file_field": annotation_data.get("audio_file"),
        "annotation_type": "human_verified_speaker_diarization",
        "speech_intervals_after_union": len(intervals),
        "total_clips": len(records),
        "train_clips": len(train),
        "validation_clips": len(val),
        "sample_rate_hz": SAMPLE_RATE,
        "clip_seconds": CLIP_SECONDS,
        "created_at": stamp,
        "label_definition": "speech is the union of all annotated speaker intervals; all remaining frames are non-speech"
    }
    (run_dir/"run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))

    print(f"Training clips: {len(train)} | validation clips: {len(val)}")
    print("Starting vendor Silero training loop...")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(TUNING_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, str(TUNE_SCRIPT.resolve())],
                   cwd=str(run_dir), env=env, check=True)

    model_path = Path(config.model_save_path)
    if not model_path.is_file():
        raise RuntimeError("Training ended but the configured checkpoint was not created.")
    print("VAD fine-tuning completed:", model_path)

    # Generate Speech / No-speech predictions using the fine-tuned model.
    prediction_path = generate_vad_predictions(
        model_path=model_path,
        audio=audio,
        audio_path=audio_path,
        output_dir=run_dir
    )

    print("VAD prediction JSON:", prediction_path)
    print("\nVAD fine-tuning completed.")
    print("New checkpoint:", model_path)
    print("Run artifacts:", run_dir)


if __name__ == "__main__":
    main()

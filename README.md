# Speech Diarization Project (modular version)

This folder separates the workflow into five inference stages and one shared JSON helper. The original `Final_VAD (2).ipynb` fine-tuning loop is intentionally not rewritten by this package.

## Files
- `common.py`: paths, metadata, model locations, JSON schema and input lookup.
- `01_feature_extraction.py`: basic waveform features (not MFCCs or speaker embeddings).
- `02_speech_activity_detection.py`: Silero speech/no-speech timestamps; prefers the fine-tuned checkpoint.
- `03_speaker_change_detection.py`: heuristic candidate change points from adjacent ECAPA embeddings; not a trained change detector.
- `04_speech_turn_representation.py`: ECAPA embeddings for intervals inferred from candidate change points.
- `05_speech_turn_clustering.py`: agglomerative clustering of turn embeddings.
- `run_pipeline.py`: runs all five stages in order.
- `validate_outputs.py`: checks the five task JSON files.

## Setup on macOS
Use a virtual environment and install compatible versions of `numpy`, `soundfile`, `torch`, `silero-vad`, `speechbrain`, and `scipy`. The exact PyTorch wheel depends on your Mac/CPU setup; install PyTorch from its official instructions.

Put your WAV file anywhere convenient. Before running, set the absolute path and dataset/speaker count in the VS Code terminal:

```bash
export DIARIZATION_AUDIO_PATH="/absolute/path/to/your/recording.wav"
export DIARIZATION_DATASET="AMI"
export DIARIZATION_NUM_SPEAKERS="4"
python run_pipeline.py
python validate_outputs.py
```

The supplied fine-tuned checkpoint is in `models/ami_es2006d_silero_finetuned.jit`. To use another checkpoint, set `SILERO_VAD_MODEL_PATH` to its absolute path. If the checkpoint is absent, VAD explicitly falls back to pretrained Silero and records that choice in JSON.

## JSON design
Each output uses the same top-level keys: `schema_version`, `task`, `audio`, `ground_truth`, `predictions`, `evaluation`, `metadata`, `created_at`. `ground_truth` and `evaluation` remain `null` when no reference labels/evaluation were supplied to that stage; this is intentional and avoids pretending model predictions are ground truth.

## Important methodological limitations
1. `01_feature_extraction.py` calculates duration, sample rate, sample count, RMS energy and peak amplitude. It does not calculate MFCCs.
2. `03_speaker_change_detection.py` is a threshold-based heuristic over sliding windows. It can produce false positives and does not perform full diarization by itself.
3. `04_speech_turn_representation.py` treats candidate change points as boundaries and embeds the resulting intervals. These are approximate turns and can include silence.
4. `05_speech_turn_clustering.py` uses a requested speaker count; four clusters do not guarantee four correctly identified speakers.
5. JSON validity is a structural check, not proof of diarization accuracy. For real evaluation, compare predicted intervals/cluster labels against matching AMI reference annotations.


## Configuration for recordings other than AMI

Set `DIARIZATION_AUDIO_PATH` to the recording you want to process. Supported input formats depend on `soundfile`/libsndfile; WAV and FLAC are recommended. Audio is mixed to mono and resampled where the task requires 16 kHz. The original audio metadata retains the source sample rate and channel count.

Optional environment variables:

- `DIARIZATION_DATASET`: dataset label; omitted means `null`, not AMI.
- `DIARIZATION_SAMPLE_RATE`: target sample rate for speaker-change processing (default `16000`).
- `DIARIZATION_NUM_SPEAKERS`: known speaker count, or `auto`/unset when unknown. Unknown counts use `DIARIZATION_CLUSTER_DISTANCE_THRESHOLD` (default `0.35`) as a cosine-distance cut. This is a heuristic and must be validated on labeled recordings; it does not guarantee an accurate speaker count.
- `SILERO_VAD_MODEL_PATH`: path to the fine-tuned Silero checkpoint. If absent, the bundled checkpoint is used. Missing checkpoints stop the VAD stage by default; set `ALLOW_PRETRAINED_VAD_FALLBACK=true` to explicitly allow pretrained fallback.
- `SPEAKER_MODEL_DIR`: local SpeechBrain ECAPA model cache.
- `SPEAKER_CHANGE_WINDOW_SEC`, `SPEAKER_CHANGE_STEP_SEC`, `SPEAKER_CHANGE_THRESHOLD`: heuristic speaker-change parameters.
- `DIARIZATION_CLUSTER_DISTANCE_THRESHOLD`: cosine-distance cut for estimated-count clustering (default `0.35`).

Example (macOS/Linux):

```bash
export DIARIZATION_AUDIO_PATH="/absolute/path/to/your_recording.wav"
export DIARIZATION_DATASET="my_dataset"  # optional
export DIARIZATION_NUM_SPEAKERS="auto" # or e.g. 3 when known
python run_pipeline.py
```

The VAD checkpoint in this bundle was fine-tuned using AMI-derived examples. Running it on other recording domains is a generalization test, not a guarantee of equivalent accuracy.

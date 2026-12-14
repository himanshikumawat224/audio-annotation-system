# AI-Based Speaker Diarization Pipeline

A modular Python pipeline for analysing conversational audio and grouping speech turns by speaker similarity. The project processes an audio recording through five stages and stores each stage's output as a separate JSON file.

> **Scope:** This README describes the Python diarization code in `source_code_only.zip`. The React/FastAPI Audio Annotation Studio is a separate component and is not launched by this pipeline.

## 1. What the project does

Given an audio recording and, where required, a speaker-annotation JSON file, the pipeline performs:

1. **Feature extraction** – calculates basic waveform statistics and audio metadata.
2. **Voice Activity Detection (VAD)** – identifies speech intervals using Silero VAD.
3. **Speaker-change detection** – uses a fine-tuned WavLM Base Plus model and a trained classification head to estimate possible speaker-transition timestamps.
4. **Speech-turn representation** – creates approximate speech turns and extracts speaker embeddings using ECAPA-TDNN with the fine-tuned embedding weights.
5. **Speaker clustering** – compares embeddings using cosine distance and groups similar turns with agglomerative hierarchical clustering.

The output uses anonymous cluster labels. It does not identify speakers by their real-world names.

## 2. Architecture and processing flow

```text
Audio recording
      |
      v
Audio loading and preprocessing
      |
      +------------------------------+
      |                              |
      v                              v
Feature extraction              Silero VAD
(duration, sample rate,          (speech intervals)
 RMS, peak amplitude)                 |
                                      |
                                      v
                           WavLM speaker-change detection
                           (possible change timestamps)
                                      |
                                      v
                           Speech-turn generation
                           (VAD regions split at
                            candidate change points)
                                      |
                                      v
                           ECAPA-TDNN embeddings
                           (one vector per approximate turn)
                                      |
                                      v
                           Cosine distance
                                      |
                                      v
                           Agglomerative clustering
                                      |
                                      v
                           JSON task outputs
```

The five task scripts are run in dependency order by `run_pipeline.py`. Each task writes its own JSON result so intermediate results can be inspected without interpreting one large combined file.

## 3. Project structure

The archive is organised around the following main files and folders:

```text
Speech_Diarization_Project/
├── 01_feature_extraction.py
├── 02_speech_activity_detection.py
├── 03_speaker_change_detection.py
├── 04_speech_turn_representation.py
├── 05_speech_turn_clustering.py
├── run_pipeline.py
├── common.py
├── speaker_change_core.py
├── finetune_vad.py
├── finetune_speaker_change.py
├── finetune_speaker_representation.py
├── evaluate_speaker_change.py
├── evaluation/
├── experiments/
├── training/
│   └── scripts/
│       ├── prepare/
│       └── train/
├── models/
├── data/
│   └── uploaded/
├── outputs/
└── vendor/
    └── silero-vad/
```

### Main files

| File | Responsibility |
|---|---|
| `common.py` | Shared audio loading, mono conversion, resampling, configuration, metadata and JSON output helpers. |
| `speaker_change_core.py` | WavLM encoder, speaker-change classifier, window generation, checkpoint loading and event decoding. |
| `01_feature_extraction.py` | Duration, sample rate, sample count, RMS energy and peak amplitude. |
| `02_speech_activity_detection.py` | Silero VAD inference and speech timestamps. |
| `03_speaker_change_detection.py` | WavLM-based speaker-change probability estimation and timestamp decoding. |
| `04_speech_turn_representation.py` | Creates approximate turns from VAD/change outputs and extracts ECAPA-TDNN embeddings. |
| `05_speech_turn_clustering.py` | Clusters turn embeddings using cosine distance and agglomerative clustering. |
| `run_pipeline.py` | Executes all five tasks in dependency order. |
| `validate_outputs.py` | Checks the expected task JSON files and their structure. |
| `finetune_vad.py` | Fine-tunes Silero VAD from audio and speaker-labelled annotation JSON. |
| `finetune_speaker_change.py` | Fine-tunes the WavLM-based speaker-change classifier. |
| `finetune_speaker_representation.py` | Fine-tunes the ECAPA-TDNN embedding model using clean speaker-labelled windows. |

## 4. Requirements

### Python and system requirements

- Python 3.10 or 3.11 is recommended for a compatible scientific-Python environment. Use the Python version supported by the PyTorch, torchaudio and SpeechBrain versions installed on your machine.
- FFmpeg is required for decoding audio formats that `soundfile` cannot read. `ffprobe` is used for metadata fallback.
- A CPU can run the pipeline, but model inference and training can be slow. A compatible NVIDIA GPU or Apple Silicon MPS device may accelerate supported operations.
- Internet access may be needed the first time pretrained WavLM and SpeechBrain ECAPA model files are downloaded.

### Python packages

The archive does not include a pinned `requirements.txt`. Install compatible versions of the following packages in a clean virtual environment:

```bash
python -m pip install --upgrade pip
python -m pip install numpy scipy soundfile pandas pyarrow scikit-learn
python -m pip install torch torchaudio
python -m pip install transformers huggingface-hub
python -m pip install speechbrain silero-vad
python -m pip install omegaconf
```

Install PyTorch and torchaudio using the official selector for your operating system and hardware if the command above does not provide a compatible build.

Install FFmpeg:

**macOS (Homebrew):**
```bash
brew install ffmpeg
```

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install ffmpeg
```

Check the installation:

```bash
python --version
ffmpeg -version
ffprobe -version
```

## 5. Installation

Clone or extract the project, then open a terminal in the project root (the directory containing `run_pipeline.py`).

Create and activate a virtual environment:

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell:**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the packages listed in Section 4.

## 6. Cloning the Repository and Downloading Model Checkpoints

Clone the speaker-diarization branch:

```bash
git clone -b speech-diarization https://github.com/himanshikumawat224/audio-annotation-system.git
cd audio-annotation-system
```

This project uses Git LFS for the WavLM speaker-change checkpoint. Install and configure Git LFS before downloading the model:

```bash
git lfs install
git lfs pull
```

Verify that the checkpoint has been downloaded:

```bash
git lfs ls-files
```

The repository also contains the fine-tuned Silero VAD and ECAPA-TDNN checkpoints. Check that all required checkpoint files are present before running inference.

## 7. Input audio and annotation format

### Audio

`common.py` supports these extensions:

- WAV
- MP3
- FLAC
- M4A
- OGG
- WebM
- AAC

The audio loader converts multi-channel audio to mono. Tasks that require 16 kHz explicitly resample the audio to 16 kHz. For the most predictable results, use a clean WAV recording when possible.

### Speaker annotation JSON

The fine-tuning scripts expect a JSON object containing a `segments` array. Each segment must have:

- `start`: segment start time in seconds
- `end`: segment end time in seconds
- `speaker`: speaker label

Example:

```json
{
  "audio_file": "meeting.wav",
  "segments": [
    {
      "start": 0.42,
      "end": 3.18,
      "speaker": "Speaker A"
    },
    {
      "start": 3.40,
      "end": 6.75,
      "speaker": "Speaker B"
    }
  ]
}
```

The `task` field may also be present, but the training scripts primarily use `start`, `end` and `speaker`.

**Annotation requirements:**

- Timestamps must be numeric, positive-duration intervals and must correspond to the supplied audio.
- Speaker labels must be consistent throughout the recording.
- Use the same audio file that the annotation timestamps were created for.
- For VAD fine-tuning, the union of annotated speaker intervals is treated as speech and the gaps are treated as non-speech. This is safe only when the annotation covers the full region intended for VAD training. Unannotated portions must not accidentally be treated as silence.
- For speaker-change and ECAPA training, use reliable human-verified speaker labels. Overlapped or ambiguous windows may be excluded from single-speaker embedding training.

## 8. Selecting the audio recording

The task scripts use `common.get_audio_path()` to select the recording. The priority is:

1. `DIARIZATION_AUDIO_PATH`, if set.
2. A single supported audio file in `data/uploaded/`.
3. The default AMI path `data/ES2006d.Mix-Headset.wav`, if that file exists.

If more than one audio file is in `data/uploaded/`, set `DIARIZATION_AUDIO_PATH` explicitly.

### macOS/Linux

```bash
export DIARIZATION_AUDIO_PATH="/absolute/path/to/meeting.wav"
export DIARIZATION_DATASET="my_dataset"
```

### Windows PowerShell

```powershell
$env:DIARIZATION_AUDIO_PATH = "C:\path\to\meeting.wav"
$env:DIARIZATION_DATASET = "my_dataset"
```

The `DIARIZATION_DATASET` label is optional. It is stored as metadata and does not change the model.

**Important:** `01_feature_extraction.py` also asks interactively for the audio path and annotation JSON path. Set `DIARIZATION_AUDIO_PATH` to the same audio file before running the complete pipeline so that the remaining stages use the same recording.

## 9. Running the five-task inference pipeline

Before running, make sure the required model checkpoints are present (see Section 9).

From the project root:

```bash
python run_pipeline.py
```

The feature-extraction task prompts for:
1. The audio file path.
2. The corresponding annotation JSON path.

The remaining tasks obtain the audio path from `common.py` and consume the JSON outputs created by earlier stages.

### Run individual tasks

Each task can also be run separately:

```bash
python 01_feature_extraction.py
python 02_speech_activity_detection.py
python 03_speaker_change_detection.py
python 04_speech_turn_representation.py
python 05_speech_turn_clustering.py
```

Run them in the order shown above. Tasks 04 and 05 require outputs from earlier stages. Running a downstream task before its required JSON input exists will result in a missing-file error.

## Running the Pipeline on a New Recording

To process a new recording:

1. Prepare the audio file.
2. Prepare the corresponding speaker-annotation JSON file.
3. Set the audio path using `DIARIZATION_AUDIO_PATH`.
4. Run the pipeline from the project root.

macOS/Linux:

```bash
export DIARIZATION_AUDIO_PATH="/absolute/path/to/meeting.wav"
python run_pipeline.py
```

Windows PowerShell:

```powershell
$env:DIARIZATION_AUDIO_PATH = "C:\path\to\meeting.wav"
python run_pipeline.py
```

The feature-extraction task also requests the corresponding annotation JSON path. The remaining tasks use the same audio recording and the outputs generated by earlier stages.

**Important:** The pipeline performs inference using existing checkpoints. It does not automatically fine-tune the models whenever a new audio file is uploaded.

## 10. Model checkpoints

The inference pipeline expects the following checkpoints:

| Component | Expected checkpoint | Purpose |
|---|---|---|
| Silero VAD | `models/ami_es2006d_silero_finetuned.jit` | Fine-tuned speech activity detection. |
| WavLM speaker-change classifier | `wavlm_frontend_training_outputs/best_wavlm_speaker_change.pt` | Fine-tuned speaker-change prediction head and configuration. |
| ECAPA-TDNN representation | `ecapa_frontend_training_outputs/best_ecapa_frontend_finetuned.pt` | Fine-tuned ECAPA embedding-model weights. |

The fine-tuned WavLM speaker-change checkpoint is stored using Git LFS. Run `git lfs pull` after cloning to download it. The fine-tuned Silero VAD and ECAPA-TDNN checkpoints are included in the repository. A fresh clone should contain the checkpoints required for inference, provided Git LFS downloads complete successfully.

### VAD checkpoint override

```bash
export SILERO_VAD_MODEL_PATH="/absolute/path/to/silero_vad_finetuned.jit"
```

If the fine-tuned VAD checkpoint is missing, inference stops by default. To explicitly allow pretrained Silero fallback:

```bash
export ALLOW_PRETRAINED_VAD_FALLBACK=true
```

The fallback choice is recorded in the VAD output metadata. It is not the same as using the fine-tuned checkpoint.

### Speaker-change checkpoint override

```bash
export SPEAKER_CHANGE_CHECKPOINT="/absolute/path/to/best_wavlm_speaker_change.pt"
```

Optional inference overrides:

```bash
export SPEAKER_CHANGE_THRESHOLD="0.5"
export SPEAKER_CHANGE_STEP_SEC="0.25"
export SPEAKER_CHANGE_MIN_GAP_SEC="1.0"
```

If these variables are not set, the task uses the settings stored in the checkpoint (or its documented legacy defaults).

## 11. Fine-tuning the models

Fine-tuning is a separate activity from running the five-task inference pipeline. It requires labelled audio and annotation JSON. It is not automatically performed for every new recording.

### 11.1 Fine-tune Silero VAD

Run:

```bash
python finetune_vad.py
```

The script interactively asks for the audio path and annotation JSON path. It prepares mono 16 kHz training clips, creates train/validation manifests and invokes the bundled Silero training code under `vendor/silero-vad/`.

The run is saved under:

```text
outputs/runs/vad/<timestamp>/
```

The directory contains the run configuration, metadata, train/validation data, fine-tuned TorchScript checkpoint and VAD prediction JSON (when generation completes).

To use the newly trained checkpoint in the inference pipeline:

```bash
export SILERO_VAD_MODEL_PATH="/absolute/path/to/outputs/runs/vad/<timestamp>/silero_vad_finetuned.jit"
```

### 11.2 Fine-tune WavLM speaker-change detection

One recording:

```bash
python finetune_speaker_change.py \
  --audio "/path/to/meeting.wav" \
  --annotations "/path/to/meeting_annotations.json"
```

Multiple recordings (repeat the audio/annotation pair):

```bash
python finetune_speaker_change.py \
  --audio "/path/to/meeting1.wav" --annotations "/path/to/meeting1.json" \
  --audio "/path/to/meeting2.wav" --annotations "/path/to/meeting2.json"
```

Or provide a manifest JSON:

```json
[
  {
    "audio": "meeting1.wav",
    "annotations": "meeting1.json",
    "annotated_end_sec": 180.0
  },
  {
    "audio": "meeting2.wav",
    "annotations": "meeting2.json"
  }
]
```

Save the manifest as `recordings.json` and run:

```bash
python finetune_speaker_change.py --manifest recordings.json
```

Useful options:

```bash
python finetune_speaker_change.py --help
```

Supported options include `--output-dir`, `--epochs`, `--patience`, `--batch-size`, `--step-sec`, `--head`, `--bridge-gap-sec`, `--min-distance-sec`, `--split` and `--val-fraction`.

The default output directory is `wavlm_frontend_training_outputs/`. The best checkpoint is saved as:

```text
wavlm_frontend_training_outputs/best_wavlm_speaker_change.pt
```

The script also writes training metrics and per-recording change-prediction JSON files. The checkpoint stores the model configuration and selected decoding settings used by inference.

### 11.3 Fine-tune ECAPA-TDNN speaker representation

Run:

```bash
python finetune_speaker_representation.py
```

The script asks for the audio path and speaker-annotation JSON path. It forms two-second windows with one-second steps, uses clean single-speaker windows for supervised training, and skips windows that do not meet the configured speaker-dominance requirement.

Options:

```bash
python finetune_speaker_representation.py --help
```

The script supports `--output-dir`, `--epochs` and `--batch-size`.

The default output directory is `ecapa_frontend_training_outputs/`. The checkpoint is saved as:

```text
ecapa_frontend_training_outputs/best_ecapa_frontend_finetuned.pt
```

The inference script `04_speech_turn_representation.py` expects this checkpoint at that location.

## 12. Clustering configuration

The clustering stage uses cosine distance and average-linkage agglomerative hierarchical clustering.

### Known number of speakers

Set the expected number of speakers:

**macOS/Linux:**
```bash
export DIARIZATION_NUM_SPEAKERS="4"
```

**Windows PowerShell:**
```powershell
$env:DIARIZATION_NUM_SPEAKERS = "4"
```

### Unknown number of speakers

Use automatic/unknown mode:

```bash
export DIARIZATION_NUM_SPEAKERS="auto"
```

In this mode, the clustering script uses `DIARIZATION_CLUSTER_DISTANCE_THRESHOLD` (default `0.35`) as a cosine-distance cut:

```bash
export DIARIZATION_CLUSTER_DISTANCE_THRESHOLD="0.35"
```

This is a heuristic. It estimates a cluster count and does not guarantee that the number of clusters equals the true number of speakers.

## 13. Output files

The pipeline writes task JSON files to:

```text
outputs/json/
```

The filename pattern is:

```text
<recording_id>_<task_name>.json
```

The five task names are:

- `<recording_id>_feature_extraction.json`
- `<recording_id>_speech_activity_detection.json`
- `<recording_id>_speaker_change_detection.json`
- `<recording_id>_speech_turn_representation.json`
- `<recording_id>_speech_turn_clustering.json`

Each task JSON uses the shared structure:

```json
{
  "schema_version": "1.0",
  "task": "task_name",
  "audio": {
    "recording_id": "meeting",
    "audio_file": "/absolute/path/to/meeting.wav",
    "duration_sec": 120.0,
    "sample_rate_hz": 48000,
    "channels": 2,
    "num_samples": 5760000,
    "dataset": "my_dataset"
  },
  "ground_truth": null,
  "predictions": [],
  "evaluation": null,
  "metadata": {},
  "created_at": "UTC timestamp"
}
```

The example above shows the common envelope only. The contents of `predictions` differ by task: waveform features, speech intervals, speaker-change events, embeddings/turn timestamps or cluster assignments. `ground_truth` and `evaluation` may remain `null` when those values are not generated by that task.

After the pipeline completes, validate the generated task files:

```bash
python validate_outputs.py
```

Validation checks the output structure. It does not establish diarization accuracy or replace comparison against human reference annotations.

## 14. Evaluation

The repository contains evaluation utilities under `evaluation/` and a speaker-change evaluation script. Check the available options before running a specific evaluation:

```bash
python evaluate_speaker_change.py --help
```

Evaluation requires compatible reference annotations for the same audio and annotated time range. A prediction JSON by itself is not ground truth. For diarization evaluation, compare the predicted speech intervals and speaker/cluster assignments with the corresponding human reference labels using a suitable metric such as DER.

## 15. Important limitations and interpretation

- **Feature extraction is basic signal analysis.** It calculates duration, sample rate, sample count, RMS energy and peak amplitude. It does not calculate MFCCs or speaker embeddings.
- **VAD detects speech activity, not speaker identity.** The VAD output only marks speech regions.
- **Speaker-change timestamps are candidate boundaries.** WavLM predicts possible transitions; it does not assign the final speaker identity.
- **Speech turns are approximate.** They are generated by combining VAD regions with predicted change points. A boundary error can cause a turn to contain part of another speaker or silence.
- **Embeddings are not names.** ECAPA-TDNN produces numerical voice representations. Speaker clusters are assigned later.
- **Clustering can be wrong.** Similar voices, short turns, noise and overlapping speech can lead to incorrect grouping.
- **Overlap is not separated into independent speaker streams by this pipeline.** The ECAPA training script skips ambiguous/overlapped windows for single-speaker supervised training.
- **Training data quality matters.** Fine-tuning needs reliable speaker labels and sufficient clean examples. A small dataset can lead to unstable validation results.
- **VAD labels are derived from annotated intervals.** Gaps are treated as non-speech by the VAD training preparation. This assumption is unsafe if the annotation is incomplete.
- **No accuracy guarantee is implied by successful execution or valid JSON.** Evaluate on held-out, correctly annotated recordings before making performance claims.

## 16. Troubleshooting

| Problem | What to check |
|---|---|
| `No audio file found` | Set `DIARIZATION_AUDIO_PATH` or place exactly one supported file in `data/uploaded/`. |
| Multiple uploaded audio files found | Set `DIARIZATION_AUDIO_PATH` to the exact file to process. |
| VAD checkpoint not found | Check `models/ami_es2006d_silero_finetuned.jit` or set `SILERO_VAD_MODEL_PATH`. Only enable pretrained fallback deliberately. |
| WavLM checkpoint not found | Run `finetune_speaker_change.py` or set `SPEAKER_CHANGE_CHECKPOINT` to a compatible checkpoint. |
| ECAPA fine-tuned checkpoint not found | Run `finetune_speaker_representation.py` and confirm the checkpoint exists in `ecapa_frontend_training_outputs/`. |
| Missing previous-stage JSON | Run the pipeline from the beginning, or run the missing upstream task first. |
| Audio decoding error | Install FFmpeg and confirm that the file is readable and not corrupted. |
| Too few clean speaker windows for ECAPA training | Provide more verified speaker-labelled audio with sufficient clean, non-overlapping speech for at least two speakers. |
| Unexpected cluster count | Check the expected speaker count or distance threshold and inspect the embeddings and annotations. |

## Requirements for Reproducing Training

Running inference and reproducing model training are two different requirements.

### For inference

You need:
- The Python dependencies.
- The required fine-tuned model checkpoints.
- A new audio recording.
- The corresponding annotation JSON when requested by the task.

### For fine-tuning

You additionally need:
- The original audio recordings.
- Human-verified speaker annotations.
- Sufficient clean speech examples for the relevant training task.
- Appropriate training and validation data.

The original training datasets and uploaded recordings are not included in the repository. Users must provide their own audio and annotation files.

Training outputs are generated locally and saved in their respective output directories. Refer to Section 10 for the commands and options for each fine-tuning script.

## 17. Reproducibility

For repeatable experiments, record:

- Audio file and annotation file used.
- Dataset/session label.
- Python and package versions.
- Checkpoint paths.
- Speaker-change threshold, step and minimum event spacing.
- Expected speaker count or clustering distance threshold.
- Training arguments, random seed and generated training metrics.

Do not overwrite or mix outputs from different recordings or experiments when comparing results.

## 18. Separation from the Audio Annotation Studio

The React/FastAPI Audio Annotation Studio is a separate application. It supports audio upload/YouTube import, waveform viewing, manual segment annotation and JSON export. This Python repository consumes audio and annotation JSON files; it does not start the React frontend or FastAPI server.

To use annotations created in the Studio, export the JSON and provide the corresponding original audio file to the Python pipeline. Make sure the annotation timestamps refer to that exact recording.

## 19. Docker Usage

A CPU-based Docker image is available on Docker Hub.

**Docker Hub:** https://hub.docker.com/r/khushiiii06/speaker-diarization

### Pull the image

```bash
docker pull khushiiii06/speaker-diarization:latest

from pathlib import Path
import torch
import torchaudio
import pandas as pd

# 1. File paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "silero_es2002_finetuned.jit"

AUDIO_PATH = (
    Path.home()
    / "Documents/CDAC INTERNSHIP/DATASETS/ICSI MEETING/Signals/Bed005/Bed005.interaction.wav"
)

OUTPUT_PATH = PROJECT_DIR / "outputs" / "bed005_vad_predictions.csv"

# 2. Load the fine-tuned model
model = torch.jit.load(str(MODEL_PATH), map_location="cpu")
model.eval()

# 3. Load audio
audio, sr = torchaudio.load(str(AUDIO_PATH))

# Convert stereo audio to mono
if audio.shape[0] > 1:
    audio = audio.mean(dim=0, keepdim=True)

# Silero VAD expects 16 kHz for 512-sample windows
if sr != 16000:
    audio = torchaudio.transforms.Resample(sr, 16000)(audio)
    sr = 16000

print(f"Audio duration: {audio.shape[1] / sr / 60:.2f} minutes")
print(f"Sample rate: {sr} Hz")
print("Running fine-tuned VAD model...")

# 4. Run sequential inference
window_size = 512
timestamps = []
speech_probs = []

with torch.inference_mode():
    # audio_forward resets its internal states and processes
    # the complete supplied audio sequentially.
    probabilities = model.audio_forward(audio, sr)

    # Expected shape: (batch, number_of_windows)
    probabilities = probabilities.squeeze(0).reshape(-1)

    for i, prob in enumerate(probabilities.tolist()):
        start = i * window_size / sr
        end = min((i + 1) * window_size / sr, audio.shape[1] / sr)

        timestamps.append((start, end))
        speech_probs.append(float(prob))

# 5. Convert probabilities to labels
threshold = 0.5
rows = []

for (start, end), prob in zip(timestamps, speech_probs):
    rows.append({
        "Start": round(start, 3),
        "End": round(end, 3),
        "Speech_probability": round(prob, 4),
        "Label": "Speech" if prob >= threshold else "No-speech",
    })

# 6. Save results
df = pd.DataFrame(rows)
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print(f"\nPredictions saved to:\n{OUTPUT_PATH}")
print("\nFirst 10 predictions:")
print(df.head(10).to_string(index=False))

print("\nPredicted label counts:")
print(df["Label"].value_counts())


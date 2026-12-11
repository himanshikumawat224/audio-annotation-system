
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found")

client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(timeout=60000)
)

print(f"Testing: {model}")
print("Starting background request...")

try:
    task = client.interactions.create(
        model=model,
        input="Reply with exactly: GEMINI_OK",
        background=True
    )

    print("Task ID:", task.id)
    print("Initial status:", task.status)

    for attempt in range(12):
        if task.status == "completed":
            print("\nSUCCESS:")
            print(task.output_text)
            break

        if task.status == "failed":
            print("\nGeneration failed:")
            print(task.error)
            break

        time.sleep(5)
        task = client.interactions.get(task.id)
        print("Current status:", task.status)

    else:
        print("\nStill processing after 60 seconds.")

except Exception as error:
    print("\nERROR:", type(error).__name__)
    print(error)

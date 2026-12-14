import os
import time
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv
from google.genai import Client, types

dotenv_path = Path(__file__).resolve().parent.parent / "google-rag" / ".env"
load_dotenv(dotenv_path)

api_key = os.environ.get("GOOGLE_API_KEY")
if not api_key:
    sys.exit("GOOGLE_API_KEY not found")

client = Client(api_key=api_key)

prompt = """A realistic live-action video of a person holding a white A4 sheet of paper. The person is sitting in a well-lit indoor room with neutral background. We see their torso, shoulders, and arms clearly (no face needed). The person holds a white A4 sheet of paper with clear, large handwritten text in black marker reading: "Vika96", "05.06.26", "blacktowhite.net". Start with the paper held flat and fully visible toward the camera so all text is perfectly readable. Then, while holding it with both hands, slowly crumple the paper into a ball. After it is fully crumpled, immediately start uncrumpling it carefully, smooth it out, and hold it flat again toward the camera so the handwriting is clearly legible once more. Subtle natural hand and arm movements throughout. The entire sequence lasts 7-8 seconds. High resolution, clear focus, natural lighting, no filters, no digital effects, no text overlays, no music. Real physical paper texture and natural hand movements. Documentary style."""

print("Starting Veo 2 video generation...")
print(f"Model: veo-3.1-generate-preview")
print(f"Prompt length: {len(prompt)} chars")

operation = client.models.generate_videos(
    model="veo-3.1-generate-preview",
    prompt=prompt,
    config=types.GenerateVideosConfig(
        number_of_videos=1,
        duration_seconds=8,
    ),
)

print(f"Operation started: {operation.name}")

while not operation.done:
    print("Waiting 30s...")
    time.sleep(30)
    operation = client.operations.get(operation)

video = operation.response.generated_videos[0].video

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "veo_video.mp4"

if video.video_bytes:
    print(f"Saving video to {output_path}...")
    video.save(str(output_path))
elif video.uri:
    print(f"Downloading video from {video.uri}...")
    resp = requests.get(video.uri, headers={"x-goog-api-key": api_key}, timeout=300)
    resp.raise_for_status()
    output_path.write_bytes(resp.content)
else:
    print("No video data or URI found in response")
    print(f"Full response: {operation.response}")
    sys.exit(1)

print(f"Done! Video saved to {output_path}")

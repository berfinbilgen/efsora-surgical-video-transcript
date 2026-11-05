import os
import json
import time
from google import genai
from google.genai import types

# ============ AYARLAR ============
API_KEY = "AQ.Ab8RN6KrBTOqeyi5EUed7ZytHU0m21rwZa9XZiG7mzcBJNLrkQ"
FRAMES_DIR = "./extracted_frames"
OUTPUT_JSON = "./gemini_labels.json"
FRAME_LIMIT = 10
# ==================================

client = genai.Client(api_key=API_KEY)

PROMPT = """This image is a single frame from a LAPAROSCOPIC (manual, non-robotic) cholecystectomy — gallbladder removal surgery.
Do NOT assume this is robot-assisted. Do NOT mention the kidney unless you are certain it is visible.
In 1-2 sentences, describe only what is directly visible: surgical instruments present, their approximate position in the frame, and any identifiable anatomical structures (e.g. liver, gallbladder, cystic duct, surrounding tissue)."""

def label_frames(frames_dir, output_json, frame_limit=None):
    frame_files = sorted(os.listdir(frames_dir))
    if frame_limit:
        frame_files = frame_files[:frame_limit]

    results = []

    for i, fname in enumerate(frame_files):
        frame_path = os.path.join(frames_dir, fname)

        try:
            with open(frame_path, "rb") as f:
                image_bytes = f.read()

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    PROMPT
                ]
            )

            caption = response.text.strip()
            results.append({"frame": fname, "caption": caption})
            print(f"[{i+1}/{len(frame_files)}] {fname}: {caption[:80]}...")

        except Exception as e:
            print(f"HATA ({fname}): {e}")
            results.append({"frame": fname, "caption": None, "error": str(e)})

        time.sleep(1)

        if (i + 1) % 20 == 0:
            with open(output_json, "w") as f:
                json.dump(results, f, indent=2)

    with open(output_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nBİTTİ. {len(results)} frame etiketlendi -> {output_json}")


if __name__ == "__main__":
    label_frames(FRAMES_DIR, OUTPUT_JSON, FRAME_LIMIT)
import os
import cv2
import json
import subprocess

# ============ AYARLAR ============
VIDEO_PATH = "./video_10dk.mp4"
FRAME_INTERVAL = 15
MAX_MINUTES = 5  # ilk test için sadece 5 dakika
FRAMES_DIR = "./extracted_frames"
TEST_JSON_PATH = "./test_input/test_data.json"
RESULT_FOLDER = "./results"
CHECKPOINT_PATH = "./EndoChat/endochat_checkpoint"
QUESTION = "<image>\nThis is a frame from a laparoscopic cholecystectomy (gallbladder removal) surgery. Describe what is visible in this surgical scene."
# ==================================

def extract_frames(video_path, frame_interval, max_minutes, frames_dir):
    os.makedirs(frames_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        raise ValueError(f"Video açılamadı veya fps okunamadı: {video_path}")

    max_frame_idx = total_frames if max_minutes is None else int(max_minutes * 60 * fps)
    print(f"FPS: {fps}, Toplam frame: {total_frames}, İşlenecek frame: {max_frame_idx}")

    frame_idx = 0
    saved_frame_paths = []

    while frame_idx < max_frame_idx:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            frame_path = os.path.join(frames_dir, f"frame_{frame_idx:07d}.jpg")
            cv2.imwrite(frame_path, frame)
            saved_frame_paths.append((frame_idx, frame_path))
        frame_idx += 1

    cap.release()
    print(f"Toplam {len(saved_frame_paths)} frame kaydedildi.")
    return saved_frame_paths, fps


def build_test_json(saved_frame_paths, question, json_path):
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    test_data = []
    for frame_idx, frame_path in saved_frame_paths:
        test_data.append({
            "id": f"frame_{frame_idx}",
            "images": [os.path.abspath(frame_path)],
            "messages": [{"content": question}, {"content": ""}],
            "main_tag": "description"
        })
    with open(json_path, "w") as f:
        json.dump(test_data, f, indent=2)
    print(f"{len(test_data)} kayıt JSON'a yazıldı: {json_path}")


def run_inference(checkpoint_path, test_json_path, result_folder):
    os.makedirs(result_folder, exist_ok=True)
    cmd = [
        "python3", "inference_batch.py",
        "--model_id", os.path.abspath(checkpoint_path),
        "--test_data_path", os.path.abspath(test_json_path),
        "--result_folder", os.path.abspath(result_folder),
    ]
    print("Çalıştırılıyor:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd="EndoChat/accessory")

if __name__ == "__main__":
    frame_paths, fps = extract_frames(VIDEO_PATH, FRAME_INTERVAL, MAX_MINUTES, FRAMES_DIR)
    build_test_json(frame_paths, QUESTION, TEST_JSON_PATH)
    run_inference(CHECKPOINT_PATH, TEST_JSON_PATH, RESULT_FOLDER)
    print(f"\nBİTTİ. Sonuçlar: {RESULT_FOLDER}/test_result.json")
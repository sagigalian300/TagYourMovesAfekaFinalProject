"""
Automated Player Crop Capture Tool via Object Detection MS.

Sends current video frames to the Object Detection Microservice (POST /detect)
to extract all detected player bounding boxes automatically into the dataset.

Controls:
    - ENTER / SPACE : Send frame to MS & Auto-Crop ALL detected players
    - 'c'           : Manual ROI Crop with mouse (fallback)
    - 'f'           : Save full frame
    - 'p'           : Pause / Resume playback
    - 'a' / 'd'     : Skip Backward / Forward 5 seconds
    - '+' / '-'     : Speed Up / Slow Down playback
    - 'q' / ESC     : Save video progress checkpoint & QUIT
"""

import os
import cv2
import json
import requests
import numpy as np
from datetime import datetime

# Configuration
DATASET_DIR = "basketball_shirt_dataset"
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
PROGRESS_FILE = os.path.join(DATASET_DIR, ".capture_progress.json")
VIDEO_PATH = "game_video.mp4"  # Replace with your video file path
DETECTION_MS_URL = "http://localhost:8001/detect"


def save_image(img_crop: np.ndarray, prefix: str = "player_crop") -> bool:
    """Saves an image crop to the dataset images directory with a unique timestamp."""
    if img_crop is None or img_crop.size == 0:
        return False
    os.makedirs(IMAGES_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"{prefix}_{timestamp}.jpg"
    filepath = os.path.join(IMAGES_DIR, filename)
    return cv2.imwrite(filepath, img_crop)


def load_video_checkpoint(video_name: str) -> float:
    """Loads saved video timestamp in milliseconds."""
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r") as f:
                data = json.load(f)
                return data.get(video_name, 0.0)
        except Exception:
            return 0.0
    return 0.0


def save_video_checkpoint(video_name: str, msec: float) -> None:
    """Saves current video timestamp to checkpoint file."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    data = {}
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r") as f:
                data = json.load(f)
        except Exception:
            data = {}
    
    data[video_name] = msec
    with open(PROGRESS_FILE, "w") as f:
        json.dump(data, f)


def request_ms_player_crops(frame: np.ndarray, frame_number: int, timestamp_ms: float) -> int:
    """Encodes frame to JPEG, calls Object Detection MS, and saves crops of detected players."""
    success, encoded_img = cv2.imencode(".jpg", frame)
    if not success:
        print("[Error] Failed to encode frame to JPEG.")
        return 0

    files = {
        'image': ('frame.jpg', encoded_img.tobytes(), 'image/jpeg')
    }
    data = {
        'frame_number': str(frame_number),
        'timestamp_ms': str(timestamp_ms)
    }

    try:
        response = requests.post(DETECTION_MS_URL, files=files, data=data, timeout=5.0)
        if response.status_code != 200:
            print(f"[MS Error] Status {response.status_code}: {response.text}")
            return 0

        res_data = response.json()
        players = res_data.get("players", [])
        
        saved_count = 0
        img_h, img_w = frame.shape[:2]

        for idx, player in enumerate(players):
            x1 = max(0, int(player.get("x1", 0)))
            y1 = max(0, int(player.get("y1", 0)))
            x2 = min(img_w, int(player.get("x2", 0)))
            y2 = min(img_h, int(player.get("y2", 0)))

            w = x2 - x1
            h = y2 - y1

            # Ignore tiny artifact boxes
            if w > 15 and h > 20:
                crop = frame[y1:y2, x1:x2]
                if save_image(crop, prefix=f"auto_player_{idx}"):
                    saved_count += 1

        print(f"[Auto-Crop MS] Found {len(players)} players -> Successfully saved {saved_count} crops.")
        return saved_count

    except requests.exceptions.RequestException as e:
        print(f"[MS Connection Error] Could not reach {DETECTION_MS_URL}: {e}")
        return 0


def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"[Error] Video file '{VIDEO_PATH}' not found! Update VIDEO_PATH in script.")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[Error] Could not open video file '{VIDEO_PATH}'.")
        return

    video_filename = os.path.basename(VIDEO_PATH)
    saved_msec = load_video_checkpoint(video_filename)
    if saved_msec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, saved_msec)
        print(f"[Checkpoint] Resumed video from {saved_msec / 1000.0:.2f} seconds.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    delay = int(1000 / fps)

    window_name = "TAGYOURMOVES - Auto Player Crop Grabber (MS Powered)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("\n" + "=" * 70)
    print("  TAGYOURMOVES - Auto Player Crop Grabber (Object Detection MS)")
    print("=" * 70)
    print("  Controls:")
    print("    - ENTER / SPACE : Send frame to MS & Auto-Crop ALL Players")
    print("    - 'c'           : Manual Mouse Crop (Fallback)")
    print("    - 'f'           : Save Full Frame")
    print("    - 'p'           : Pause / Resume Playback")
    print("    - 'a' / 'd'     : Skip -5s / +5s")
    print("    - '+' / '-'     : Speed Up / Slow Down Playback")
    print("    - 'q' / ESC     : Save checkpoint & QUIT")
    print("=" * 70 + "\n")

    is_paused = False
    saved_crops_total = 0

    while cap.isOpened():
        if not is_paused:
            ret, frame = cap.read()
            if not ret:
                print("[Info] End of video reached.")
                break

        display_frame = frame.copy()
        current_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        frame_num = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        # HUD Text Overlay
        status_text = "PAUSED" if is_paused else "PLAYING"
        hud_text = f"Time: {current_msec / 1000.0:.1f}s | Status: {status_text} | Saved: {saved_crops_total} crops"
        cv2.putText(display_frame, hud_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame, "ENTER/SPACE: Auto-Crop MS Players | C: Manual Crop | P: Pause", (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow(window_name, display_frame)
        key = cv2.waitKey(0 if is_paused else delay) & 0xFF

        # AUTO-CROP via MS: ENTER (13) or SPACE (32)
        if key == 13 or key == 32:
            print(f"[Processing] Sending frame #{frame_num} ({current_msec:.1f}ms) to Object Detection MS...")
            saved_new = request_ms_player_crops(frame, frame_num, current_msec)
            saved_crops_total += saved_new
            save_video_checkpoint(video_filename, current_msec)

        # MANUAL FALLBACK CROP (c key)
        elif key == ord('c'):
            roi = cv2.selectROI("Crop Player (Drag Box -> Press ENTER/SPACE to Confirm, C to Cancel)", 
                                frame, showCrosshair=True)
            cv2.destroyWindow("Crop Player (Drag Box -> Press ENTER/SPACE to Confirm, C to Cancel)")
            
            x, y, w, h = roi
            if w > 10 and h > 10:
                player_crop = frame[y:y+h, x:x+w]
                if save_image(player_crop, prefix="manual_crop"):
                    saved_crops_total += 1
                    save_video_checkpoint(video_filename, current_msec)

        # Save Full Frame (f key)
        elif key == ord('f'):
            save_image(frame, prefix="full_frame")
            saved_crops_total += 1
            save_video_checkpoint(video_filename, current_msec)

        # Toggle Pause (p key)
        elif key == ord('p'):
            is_paused = not is_paused

        # Skip Forward +5s (d key)
        elif key == ord('d'):
            cap.set(cv2.CAP_PROP_POS_MSEC, current_msec + 5000)

        # Skip Backward -5s (a key)
        elif key == ord('a'):
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0, current_msec - 5000))

        # Speed Up (+ key)
        elif key == ord('+') or key == ord('='):
            delay = max(1, delay - 5)

        # Slow Down (- key)
        elif key == ord('-'):
            delay += 5

        # Save Checkpoint & Quit (q or ESC)
        elif key == ord('q') or key == 27:
            save_video_checkpoint(video_filename, current_msec)
            print(f"[Quit] Saved checkpoint at {current_msec / 1000.0:.2f}s. Total crops saved: {saved_crops_total}.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
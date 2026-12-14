"""
Full Video Frame Grabber for Re-ID Dataset (TAGYOURMOVES).

Loads a game video and allows quick saving of raw full-size frames into 
the 'basketball_reid_dataset/raw_frames' directory for downstream labeling.

Controls:
- ENTER / SPACE / 'f' : Save full frame image
- 'p'                 : Pause / Resume playback
- 'a' / 'd'           : Skip Backward / Forward 5 seconds
- '+' / '-'           : Speed Up / Slow Down playback
- 'q' / ESC           : Save progress checkpoint & QUIT
"""

import os
import cv2
import json
import numpy as np
from datetime import datetime

# Configuration
RAW_FRAMES_DIR = os.path.join("basketball_reid_dataset", "raw_frames")
PROGRESS_FILE = os.path.join("basketball_reid_dataset", ".capture_progress.json")
VIDEO_PATH = "game_video.mp4"  # Replace with your video file path


def save_full_frame(frame: np.ndarray, frame_num: int) -> bool:
    """Saves a full video frame to the raw_frames directory with frame number & timestamp."""
    if frame is None or frame.size == 0:
        return False
    os.makedirs(RAW_FRAMES_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"frame_{frame_num:06d}_{timestamp}.jpg"
    filepath = os.path.join(RAW_FRAMES_DIR, filename)
    return cv2.imwrite(filepath, frame)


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
    os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)
    data = {}
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r") as f:
                data = json.load(f)
        except Exception:
            data = {}
    
    data[video_name] = msec
    with open(PROGRESS_FILE, "w") as f:
        json.dump(data, f, indent=2)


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

    window_name = "TAGYOURMOVES - Full Frame Grabber"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("\n" + "=" * 65)
    print("  TAGYOURMOVES - Raw Full Frame Grabber")
    print("=" * 65)
    print("  Controls:")
    print("    - ENTER / SPACE / 'f' : Save Full Frame to raw_frames/")
    print("    - 'p'                 : Pause / Resume Playback")
    print("    - 'a' / 'd'           : Skip -5s / +5s")
    print("    - '+' / '-'           : Speed Up / Slow Down Playback")
    print("    - 'q' / ESC           : Save checkpoint & QUIT")
    print("=" * 65 + "\n")

    is_paused = False
    saved_frames_total = 0

    while cap.isOpened():
        if not is_paused:
            ret, frame = cap.read()
            if not ret:
                print("[Info] End of video reached.")
                break

        display_frame = frame.copy()
        current_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        frame_num = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        # HUD Overlay
        status_text = "PAUSED" if is_paused else "PLAYING"
        hud_text = f"Time: {current_msec / 1000.0:.1f}s | Frame: {frame_num} | Status: {status_text} | Saved: {saved_frames_total} frames"
        cv2.putText(display_frame, hud_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame, "SPACE/ENTER/F: Save Full Frame | P: Pause | A/D: Skip", (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow(window_name, display_frame)
        key = cv2.waitKey(0 if is_paused else delay) & 0xFF

        # SAVE FULL FRAME: ENTER (13), SPACE (32), or 'f'
        if key == 13 or key == 32 or key == ord('f'):
            if save_full_frame(frame, frame_num):
                saved_frames_total += 1
                save_video_checkpoint(video_filename, current_msec)
                print(f"[Saved] Frame #{frame_num} saved to {RAW_FRAMES_DIR}")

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
            print(f"[Quit] Saved checkpoint at {current_msec / 1000.0:.2f}s. Total frames saved: {saved_frames_total}.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
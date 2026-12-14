"""
Bulk Frame Extractor for Re-ID Dataset (TAGYOURMOVES).

Loads saved video timestamp from '.capture_progress.json' checkpoint and automatically 
saves 150 full-size frames into 'basketball_reid_dataset/raw_frames' spaced by 
X seconds interval provided via terminal or command-line argument.

Usage:
    python capture_bulk_frames.py --interval 2.5
    python capture_bulk_frames.py (prompts interval in terminal)
"""

import os
import cv2
import json
import argparse
import numpy as np
from datetime import datetime

# Configuration
RAW_FRAMES_DIR = os.path.join("basketball_reid_dataset", "raw_frames")
PROGRESS_FILE = os.path.join("basketball_reid_dataset", ".capture_progress.json")
VIDEO_PATH = "game_video.mp4"
TOTAL_FRAMES_TO_EXTRACT = 150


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
    """Loads saved video timestamp in milliseconds from progress file."""
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r") as f:
                data = json.load(f)
                return data.get(video_name, 0.0)
        except Exception as e:
            print(f"[Warning] Could not read checkpoint file: {e}")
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


def get_interval_from_user() -> float:
    """Prompts user in terminal if interval argument is missing."""
    while True:
        try:
            val_str = input("\n[Input] Enter interval X in seconds between frames (e.g. 1, 2.5, 0.5): ")
            val = float(val_str)
            if val > 0:
                return val
            print("[Error] Interval must be a positive number.")
        except ValueError:
            print("[Error] Invalid input. Please enter a valid number.")


def main():
    parser = argparse.ArgumentParser(description="Bulk extract 150 frames from game video based on interval.")
    parser.add_argument("-i", "--interval", type=float, help="Interval X in seconds between extracted frames.")
    args = parser.parse_args()

    interval_sec = args.interval if args.interval is not None and args.interval > 0 else get_interval_from_user()
    interval_msec = interval_sec * 1000.0

    if not os.path.exists(VIDEO_PATH):
        print(f"[Error] Video file '{VIDEO_PATH}' not found! Update VIDEO_PATH in script.")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"[Error] Could not open video file '{VIDEO_PATH}'.")
        return

    video_filename = os.path.basename(VIDEO_PATH)
    start_msec = load_video_checkpoint(video_filename)
    
    print("\n" + "=" * 65)
    print("  TAGYOURMOVES - Bulk Frame Extractor")
    print("=" * 65)
    print(f"  Target Frames : {TOTAL_FRAMES_TO_EXTRACT} frames")
    print(f"  Interval      : Every {interval_sec:.2f} seconds")
    print(f"  Start Time    : {start_msec / 1000.0:.2f}s (from checkpoint)")
    print("=" * 65 + "\n")

    current_msec = start_msec
    extracted_count = 0

    while extracted_count < TOTAL_FRAMES_TO_EXTRACT:
        cap.set(cv2.CAP_PROP_POS_MSEC, current_msec)
        ret, frame = cap.read()

        if not ret:
            print(f"[Info] Reached end of video at {current_msec / 1000.0:.2f}s.")
            break

        frame_num = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        if save_full_frame(frame, frame_num):
            extracted_count += 1
            print(f"[{extracted_count:03d}/{TOTAL_FRAMES_TO_EXTRACT}] Saved frame #{frame_num} at {current_msec / 1000.0:.2f}s")

        current_msec += interval_msec

    # Update checkpoint to the last extracted timestamp
    final_msec = max(start_msec, current_msec - interval_msec)
    save_video_checkpoint(video_filename, final_msec)
    
    cap.release()
    print("\n" + "=" * 65)
    print(f"[Success] Successfully extracted {extracted_count} frames.")
    print(f"[Checkpoint] Updated checkpoint to {final_msec / 1000.0:.2f}s.")
    print("=" * 65)


if __name__ == "__main__":
    main()
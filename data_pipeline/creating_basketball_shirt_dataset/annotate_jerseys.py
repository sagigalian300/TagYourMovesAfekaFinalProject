"""
Custom Interactive Polygon Annotator for Basketball Jerseys.

Generates normalized YOLO Segmentation format label files (.txt) for each image.
Supports polygon undo, multiple polygon segments per shirt, session checkpoints,
and image deletion ('r').

Controls:
- Left Click: Add polygon vertex
- Right Click / 'c': Close current polygon (add to current jersey)
- 'n': Finish current jersey, start a NEW jersey in the same image
- 'z': Undo last vertex (or last polygon if current is empty)
- 'd': Delete last completed polygon
- 'r': REMOVE/DELETE current image and label file, then move to NEXT
- SPACE / Enter: Save annotations and move to NEXT image
- 'b': Go BACK to previous image
- 'q' / ESC: Save progress and QUIT
"""

import os
import glob
import json
import cv2
import numpy as np
from typing import List, Tuple

# Configuration
DATASET_DIR = "basketball_shirt_dataset"
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")
PROGRESS_FILE = os.path.join(DATASET_DIR, ".progress.json")
CLASS_ID = 0  # Class 0: Jersey / Shirt

# Global State for OpenCV Mouse Callback
current_polygon: List[Tuple[int, int]] = []
completed_polygons: List[List[Tuple[int, int]]] = []


def mouse_callback(event: int, x: int, y: int, flags: int, param: None) -> None:
    """Handles mouse click events for drawing polygon vertices."""
    global current_polygon, completed_polygons

    if event == cv2.EVENT_LBUTTONDOWN:
        current_polygon.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:
        if len(current_polygon) >= 3:
            completed_polygons.append(list(current_polygon))
            current_polygon.clear()


def draw_overlay(img: np.ndarray) -> np.ndarray:
    """Draws current and completed polygons onto a copy of the image."""
    canvas = img.copy()
    overlay = img.copy()

    # 1. Draw completed polygons (Filled semi-transparent Cyan)
    for poly in completed_polygons:
        pts = np.array(poly, dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (255, 255, 0))  # Cyan fill
        cv2.polylines(canvas, [pts], True, (0, 255, 255), 2)

    cv2.addWeighted(overlay, 0.4, canvas, 0.6, 0, dst=canvas)

    # 2. Draw current active polygon (Yellow lines and Red vertices)
    if len(current_polygon) > 0:
        pts = np.array(current_polygon, dtype=np.int32)
        for pt in current_polygon:
            cv2.circle(canvas, pt, 4, (0, 0, 255), -1)  # Red dots for vertices
        if len(current_polygon) > 1:
            cv2.polylines(canvas, [pts], False, (0, 255, 255), 2)  # Yellow outline

    return canvas


def save_yolo_segmentation(label_path: str, polygons: List[List[Tuple[int, int]]], img_w: int, img_h: int) -> None:
    """Saves completed polygons to a YOLO segmentation format text file."""
    with open(label_path, "w") as f:
        for poly in polygons:
            if len(poly) < 3:
                continue
            normalized_coords = []
            for x, y in poly:
                nx = round(x / img_w, 6)
                ny = round(y / img_h, 6)
                normalized_coords.extend([f"{nx:.6f}", f"{ny:.6f}"])
            
            line = f"{CLASS_ID} " + " ".join(normalized_coords) + "\n"
            f.write(line)


def load_progress() -> int:
    """Loads the last saved image index from checkpoint file."""
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r") as f:
                data = json.load(f)
                return data.get("last_index", 0)
        except Exception:
            return 0
    return 0


def save_progress(index: int) -> None:
    """Saves the current image index to checkpoint file."""
    with open(PROGRESS_FILE, "w") as f:
        json.dump({"last_index": index}, f)


def main():
    global current_polygon, completed_polygons

    os.makedirs(LABELS_DIR, exist_ok=True)
    os.makedirs(IMAGES_DIR, exist_ok=True)

    # Find all supported images
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(IMAGES_DIR, ext)))
    image_paths.sort()

    if not image_paths:
        print(f"[Error] No images found in '{IMAGES_DIR}'. Please add images first.")
        return

    current_idx = load_progress()
    if current_idx >= len(image_paths):
        current_idx = 0

    window_name = "TAGYOURMOVES - Basketball Jersey Annotator"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n" + "=" * 65)
    print("      TAGYOURMOVES - Basketball Jersey Polygon Annotator")
    print("=" * 65)
    print("  Controls:")
    print("    - Left Click : Add polygon vertex")
    print("    - Right Click / 'c': Close current polygon segment")
    print("    - 'n'        : Finish current jersey, start new one")
    print("    - 'z'        : Undo last vertex / last polygon")
    print("    - 'd'        : Delete last completed polygon")
    print("    - 'r'        : REMOVE/DELETE image and skip")
    print("    - SPACE/Enter: Save annotations & move to NEXT image")
    print("    - 'b'        : Go BACK to previous image")
    print("    - 'q' / ESC  : Save checkpoint & QUIT")
    print("=" * 65 + "\n")

    while 0 <= current_idx < len(image_paths):
        img_path = image_paths[current_idx]
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0]
        label_path = os.path.join(LABELS_DIR, f"{base_name}.txt")

        # Skip automatically if label file exists and is not empty
        if os.path.exists(label_path) and os.path.getsize(label_path) > 0:
            current_idx += 1
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"[Warning] Could not load '{filename}', skipping...")
            current_idx += 1
            continue

        img_h, img_w = img.shape[:2]
        current_polygon.clear()
        completed_polygons.clear()

        annotated_count = len([
            f for f in os.listdir(LABELS_DIR) 
            if f.endswith('.txt') and os.path.getsize(os.path.join(LABELS_DIR, f)) > 0
        ])
        remaining_count = len(image_paths) - annotated_count

        print(f"[Progress] Annotated: {annotated_count}/{len(image_paths)} | Remaining: {remaining_count} | File: {filename}")

        while True:
            display_img = draw_overlay(img)
            cv2.imshow(window_name, display_img)

            key_raw = cv2.waitKey(20)
            if key_raw == -1:
                continue

            key = key_raw & 0xFF
            char = chr(key).lower() if 0 <= key < 128 else ""

            # Close current polygon ('c' key or Hebrew 'ב')
            if char in ['c', 'ב'] or key == ord('C'):
                if len(current_polygon) >= 3:
                    completed_polygons.append(list(current_polygon))
                    current_polygon.clear()

            # Start new jersey / segment ('n' key or Hebrew 'מ')
            elif char in ['n', 'מ'] or key == ord('N'):
                if len(current_polygon) >= 3:
                    completed_polygons.append(list(current_polygon))
                    current_polygon.clear()

            # Undo vertex or last polygon ('z' key or Hebrew 'ז')
            elif char in ['z', 'ז'] or key == ord('Z'):
                if len(current_polygon) > 0:
                    current_polygon.pop()
                elif len(completed_polygons) > 0:
                    completed_polygons.pop()

            # Delete last completed polygon ('d' key or Hebrew 'ג')
            elif char in ['d', 'ג'] or key == ord('D'):
                if len(completed_polygons) > 0:
                    completed_polygons.pop()

            # 🗑️ REMOVE current image file from disk ('r' key or Hebrew 'ר')
            elif char in ['r', 'ר'] or key == ord('R'):
                if os.path.exists(img_path):
                    os.remove(img_path)
                if os.path.exists(label_path):
                    os.remove(label_path)
                
                print(f"[Deleted] Removed '{filename}' from dataset.")
                image_paths.pop(current_idx)  # להסיר מהרשימה בזיכרון
                break  # עובר מיד לתמונה הבאה במקום

            # Save & Next Image (SPACE or Enter)
            elif key in [32, 13]:
                if len(current_polygon) >= 3:
                    completed_polygons.append(list(current_polygon))
                    current_polygon.clear()

                save_yolo_segmentation(label_path, completed_polygons, img_w, img_h)
                save_progress(current_idx + 1)
                current_idx += 1
                break

            # Previous Image ('b' key or Hebrew 'נ')
            elif char in ['b', 'נ'] or key == ord('B'):
                save_progress(max(0, current_idx - 1))
                current_idx = max(0, current_idx - 1)
                break

            # Quit ('q' key, Hebrew '/' or ESC)
            elif char in ['q', '/'] or key in [27, ord('Q')]:
                save_progress(current_idx)
                print(f"\n[Quit] Session saved at image index {current_idx + 1}/{len(image_paths)}.")
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()
    print("\n[Finished] All images annotated successfully!")


if __name__ == "__main__":
    main()
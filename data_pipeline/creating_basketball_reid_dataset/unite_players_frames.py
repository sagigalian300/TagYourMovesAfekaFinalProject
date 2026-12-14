"""
Player Re-ID Dataset Builder & Annotator (TAGYOURMOVES).

Loads full video frames from a dataset directory, queries the Object Detection
Microservice to obtain player bounding boxes, and provides a GUI to group player
crops into Person ID folders for Re-ID model training.

Controls:
- Mouse Left-Click : Assign highlighted bounding box to currently active player
- Scroll Wheel     : Scroll through player folders
- UP / DOWN        : Navigate Previous / Next Player folder
- 'f'              : Jump to specific Player ID by typing number in terminal
- 'n'              : Create a new Player ID folder (e.g., player_001, player_002)
- 1-9              : Quick-select active player index (1-9)
- 'x' / DELETE     : Move bounding box crop to 'ignore_trash' folder
- 'z'              : Undo last crop assignment
- 'a' / 'd'        : Navigate to Previous / Next frame
- 'q' / ESC        : Save progress checkpoint and EXIT
"""

import os
import glob
import json
import cv2
import requests
import numpy as np
from typing import List, Dict, Optional, Tuple

# Configuration
RAW_FRAMES_DIR = os.path.join("basketball_reid_dataset", "raw_frames")
OUTPUT_DATASET_DIR = os.path.join("basketball_reid_dataset", "train")
PROGRESS_FILE = os.path.join("basketball_reid_dataset", ".reid_progress.json")
DETECTION_MS_URL = "http://localhost:8001/detect"
IGNORE_FOLDER_NAME = "ignore_trash"


class ReIDAnnotator:
    def __init__(self):
        self.raw_image_paths: List[str] = sorted(
            glob.glob(os.path.join(RAW_FRAMES_DIR, "*.jpg")) + 
            glob.glob(os.path.join(RAW_FRAMES_DIR, "*.png"))
        )
        self.current_frame_idx: int = 0
        self.players_list: List[str] = []
        self.active_player_idx: int = 0
        self.current_boxes: List[Tuple[int, int, int, int]] = []
        self.tagged_boxes_map: Dict[str, List[Tuple[int, int, int, int]]] = {}
        self.history_stack: List[Dict] = []
        
        self.init_directories()
        self.load_checkpoint()
        self.refresh_players_list()

    def init_directories(self) -> None:
        """Ensures essential dataset directories exist."""
        os.makedirs(RAW_FRAMES_DIR, exist_ok=True)
        os.makedirs(OUTPUT_DATASET_DIR, exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DATASET_DIR, IGNORE_FOLDER_NAME), exist_ok=True)

    def refresh_players_list(self) -> None:
        """Scans the output dataset directory for player folders."""
        folders = [
            f for f in os.listdir(OUTPUT_DATASET_DIR)
            if os.path.isdir(os.path.join(OUTPUT_DATASET_DIR, f)) and f != IGNORE_FOLDER_NAME
        ]
        folders.sort()
        self.players_list = folders
        if not self.players_list:
            self.create_new_player()

    def create_new_player(self) -> str:
        """Creates a new auto-incremented player ID folder."""
        existing_ids = []
        for f in self.players_list:
            if f.startswith("player_"):
                try:
                    existing_ids.append(int(f.split("_")[1]))
                except ValueError:
                    pass
        next_id = max(existing_ids, default=0) + 1
        new_folder_name = f"player_{next_id:03d}"
        os.makedirs(os.path.join(OUTPUT_DATASET_DIR, new_folder_name), exist_ok=True)
        self.refresh_players_list()
        self.active_player_idx = len(self.players_list) - 1
        print(f"[Dataset] Created new player folder: {new_folder_name}")
        return new_folder_name

    def select_player_by_id(self, target_id_str: str) -> bool:
        """Finds and sets the active player index by numeric ID or folder name."""
        target_str = target_id_str.strip().lower()
        if not target_str.startswith("player_"):
            try:
                num = int(target_str)
                target_str = f"player_{num:03d}"
            except ValueError:
                pass

        for idx, folder in enumerate(self.players_list):
            if folder.lower() == target_str:
                self.active_player_idx = idx
                print(f"[Select] Active player set to: {folder}")
                return True
        print(f"[Select Error] Could not find folder matching '{target_id_str}'.")
        return False

    def next_player(self) -> None:
        """Selects the next player folder in the list."""
        if self.players_list:
            self.active_player_idx = (self.active_player_idx + 1) % len(self.players_list)
            print(f"[Select] Active player: {self.get_active_player_name()}")

    def prev_player(self) -> None:
        """Selects the previous player folder in the list."""
        if self.players_list:
            self.active_player_idx = (self.active_player_idx - 1) % len(self.players_list)
            print(f"[Select] Active player: {self.get_active_player_name()}")

    def load_checkpoint(self) -> None:
        """Loads tagging checkpoint and previously assigned bounding box records."""
        if os.path.exists(PROGRESS_FILE):
            try:
                with open(PROGRESS_FILE, "r") as f:
                    data = json.load(f)
                    self.current_frame_idx = data.get("current_frame_idx", 0)
                    self.tagged_boxes_map = {
                        k: [tuple(box) for box in v] 
                        for k, v in data.get("tagged_boxes_map", {}).items()
                    }
                print(f"[Checkpoint] Resumed from frame index {self.current_frame_idx}.")
            except Exception as e:
                print(f"[Warning] Failed to load checkpoint: {e}")

    def save_checkpoint(self) -> None:
        """Saves current frame index and tagged box history."""
        data = {
            "current_frame_idx": self.current_frame_idx,
            "tagged_boxes_map": self.tagged_boxes_map
        }
        with open(PROGRESS_FILE, "w") as f:
            json.dump(data, f, indent=2)

    def fetch_detections(self, image_path: str, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Queries Object Detection MS for player BBoxes in the current frame."""
        success, encoded_img = cv2.imencode(".jpg", frame)
        if not success:
            print("[Error] Failed to encode frame to JPEG.")
            return []

        files = {'image': ('frame.jpg', encoded_img.tobytes(), 'image/jpeg')}
        data = {
            'frame_number': str(self.current_frame_idx + 1),
            'timestamp_ms': '0.0'
        }

        try:
            res = requests.post(DETECTION_MS_URL, files=files, data=data, timeout=5.0)
            if res.status_code == 200:
                players = res.json().get("players", [])
                img_h, img_w = frame.shape[:2]
                boxes = []
                for p in players:
                    x1 = max(0, int(p.get("x1", 0)))
                    y1 = max(0, int(p.get("y1", 0)))
                    x2 = min(img_w, int(p.get("x2", 0)))
                    y2 = min(img_h, int(p.get("y2", 0)))
                    if (x2 - x1) > 15 and (y2 - y1) > 20:
                        boxes.append((x1, y1, x2, y2))
                print(f"[MS Detection] Successfully fetched {len(boxes)} player BBoxes.")
                return boxes
            else:
                print(f"[MS Error] Server returned HTTP status {res.status_code}: {res.text}")
        except requests.exceptions.RequestException as e:
            print(f"[Error] Could not connect to Object Detection MS at {DETECTION_MS_URL}: {e}")
        return []

    def get_active_player_name(self) -> str:
        if 0 <= self.active_player_idx < len(self.players_list):
            return self.players_list[self.active_player_idx]
        return "None"

    def get_player_preview_crops(self, player_name: str, max_crops: int = 3) -> List[np.ndarray]:
        """Loads preview crops for the active player side-panel."""
        folder_path = os.path.join(OUTPUT_DATASET_DIR, player_name)
        if not os.path.exists(folder_path):
            return []
        
        files = sorted(glob.glob(os.path.join(folder_path, "*.jpg")), reverse=True)[:max_crops]
        crops = []
        for f in files:
            img = cv2.imread(f)
            if img is not None:
                crops.append(img)
        return crops

    def save_crop_to_player(self, frame: np.ndarray, box: Tuple[int, int, int, int], target_folder: str) -> Optional[str]:
        """Crops player ROI and saves it into the specified folder."""
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        dest_dir = os.path.join(OUTPUT_DATASET_DIR, target_folder)
        os.makedirs(dest_dir, exist_ok=True)

        frame_name = os.path.basename(self.raw_image_paths[self.current_frame_idx]).split('.')[0]
        filename = f"{frame_name}_{x1}_{y1}_{x2}_{y2}.jpg"
        filepath = os.path.join(dest_dir, filename)

        cv2.imwrite(filepath, crop)
        return filepath


def render_ui(window_name: str, annotator: ReIDAnnotator, frame: np.ndarray, image_path: str):
    """Draws player bounding boxes and HUD side-panel onto the display frame."""
    display_frame = frame.copy()
    img_h, img_w = display_frame.shape[:2]
    tagged_for_this_frame = annotator.tagged_boxes_map.get(image_path, [])

    # Draw Bounding Boxes
    for box in annotator.current_boxes:
        x1, y1, x2, y2 = box
        is_tagged = box in tagged_for_this_frame
        color = (0, 255, 0) if is_tagged else (0, 165, 255)  # Green if tagged, Orange if pending
        thickness = 2 if is_tagged else 3
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, thickness)
        
        label = "TAGGED" if is_tagged else "PLAYER"
        cv2.putText(display_frame, label, (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Draw Side-Panel HUD
    active_player = annotator.get_active_player_name()
    total_players = len(annotator.players_list)
    hud_bg = np.zeros((img_h, 340, 3), dtype=np.uint8)
    
    cv2.putText(hud_bg, f"Frame: {annotator.current_frame_idx + 1}/{len(annotator.raw_image_paths)}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(hud_bg, f"Active: {active_player} ({annotator.active_player_idx + 1}/{total_players})", 
                (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    
    cv2.putText(hud_bg, "Controls:", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(hud_bg, "- Left Click  : Tag Player", (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(hud_bg, "- UP / DOWN   : Prev/Next Player Folder", (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    cv2.putText(hud_bg, "- F           : Jump to Player ID (Terminal)", (10, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    cv2.putText(hud_bg, "- Scroll Wheel: Cycle Players", (10, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(hud_bg, "- N           : New Player Folder", (10, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(hud_bg, "- Z           : Undo Tag", (10, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(hud_bg, "- A / D       : Prev/Next Frame", (10, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

    # Display Active Player Preview Crops
    previews = annotator.get_player_preview_crops(active_player)
    cv2.putText(hud_bg, f"Crops Preview ({active_player}):", (10, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    start_y = 300
    for crop in previews:
        h_c, w_c = crop.shape[:2]
        aspect = w_c / h_c
        target_h = 95
        target_w = int(target_h * aspect)
        resized_crop = cv2.resize(crop, (target_w, target_h))
        
        if start_y + target_h < img_h:
            hud_bg[start_y:start_y+target_h, 10:10+target_w] = resized_crop
            start_y += target_h + 10

    combined_view = np.hstack((display_frame, hud_bg))
    cv2.imshow(window_name, combined_view)


def on_mouse_event(event, x, y, flags, param):
    """Handles mouse events (Left-Click to tag, Scroll Wheel to cycle players)."""
    annotator: ReIDAnnotator = param["annotator"]
    frame = param["frame"]
    image_path = param["image_path"]
    window_name = param["window_name"]

    # Scroll Wheel UP (Cycle Previous Player)
    if event == cv2.EVENT_MOUSEWHEEL:
        if flags > 0:
            annotator.prev_player()
        else:
            annotator.next_player()
        render_ui(window_name, annotator, frame, image_path)
        return

    # Left Click Tagging
    if event == cv2.EVENT_LBUTTONDOWN:
        for box in annotator.current_boxes:
            x1, y1, x2, y2 = box
            if x1 <= x <= x2 and y1 <= y <= y2:
                active_player = annotator.get_active_player_name()
                saved_path = annotator.save_crop_to_player(frame, box, active_player)
                
                if saved_path:
                    if image_path not in annotator.tagged_boxes_map:
                        annotator.tagged_boxes_map[image_path] = []
                    annotator.tagged_boxes_map[image_path].append(box)

                    annotator.history_stack.append({
                        "image_path": image_path,
                        "box": box,
                        "file_path": saved_path
                    })
                    print(f"[Tagged] Box {box} assigned to -> {active_player}")
                    render_ui(window_name, annotator, frame, image_path)
                break


def main():
    annotator = ReIDAnnotator()
    if not annotator.raw_image_paths:
        print(f"[Error] No image files found in '{RAW_FRAMES_DIR}'. Add full frame images first!")
        return

    window_name = "TAGYOURMOVES - Re-ID Player Grouping Tool"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    need_fetch_detections = True

    while 0 <= annotator.current_frame_idx < len(annotator.raw_image_paths):
        image_path = annotator.raw_image_paths[annotator.current_frame_idx]
        frame = cv2.imread(image_path)
        if frame is None:
            annotator.current_frame_idx += 1
            need_fetch_detections = True
            continue

        if need_fetch_detections:
            print(f"[Processing] Frame {annotator.current_frame_idx + 1}/{len(annotator.raw_image_paths)}: {os.path.basename(image_path)}")
            annotator.current_boxes = annotator.fetch_detections(image_path, frame)
            need_fetch_detections = False

        param_dict = {
            "annotator": annotator,
            "frame": frame,
            "image_path": image_path,
            "window_name": window_name
        }
        cv2.setMouseCallback(window_name, on_mouse_event, param_dict)
        render_ui(window_name, annotator, frame, image_path)

        key = cv2.waitKeyEx(0)

        # Next Frame (D key)
        if key == ord('d'):
            if annotator.current_frame_idx < len(annotator.raw_image_paths) - 1:
                annotator.current_frame_idx += 1
                need_fetch_detections = True
            else:
                print("[Info] Already at the last frame.")

        # Prev Frame (A key)
        elif key == ord('a'):
            if annotator.current_frame_idx > 0:
                annotator.current_frame_idx -= 1
                need_fetch_detections = True
            else:
                print("[Info] Already at the first frame.")

        # Navigate Player Folders with UP Arrow (2490368 / 82)
        elif key in (2490368, 82, 0):
            annotator.prev_player()

        # Navigate Player Folders with DOWN Arrow (2621440 / 84)
        elif key in (2621440, 84, 1):
            annotator.next_player()

        # Jump to specific Player ID via Terminal Prompt ('f' key)
        elif key == ord('f'):
            user_input = input("\n[Jump Player] Enter Player Number (e.g. 5, 12, or player_012): ")
            annotator.select_player_by_id(user_input)

        # Create New Player Folder (N key)
        elif key == ord('n'):
            annotator.create_new_player()

        # Quick Select Player 1-9
        elif ord('1') <= key <= ord('9'):
            idx = key - ord('1')
            if idx < len(annotator.players_list):
                annotator.active_player_idx = idx
                print(f"[Select] Active player set to: {annotator.players_list[idx]}")

        # Undo Tag (Z key)
        elif key == ord('z'):
            if annotator.history_stack:
                last_action = annotator.history_stack.pop()
                file_path = last_action["file_path"]
                img_p = last_action["image_path"]
                box = last_action["box"]

                if os.path.exists(file_path):
                    os.remove(file_path)
                if img_p in annotator.tagged_boxes_map and box in annotator.tagged_boxes_map[img_p]:
                    annotator.tagged_boxes_map[img_p].remove(box)
                print(f"[Undo] Removed last tag for box {box}")

        # Save & Exit (Q or ESC)
        elif key == ord('q') or key == 27:
            annotator.save_checkpoint()
            print(f"[Exit] Saved progress checkpoint at frame index {annotator.current_frame_idx}.")
            break

    annotator.save_checkpoint()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
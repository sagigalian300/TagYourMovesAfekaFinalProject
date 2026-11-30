import os
import glob
import cv2
import yaml
from pathlib import Path

# ========================================================
# 1. CONFIGURATION & CONSTANTS
# ========================================================
DATASET_ROOT = "ObjectDetectionDataset"
SPLITS = ["train", "valid", "test"]

# Mapping of Class IDs to Name & Color (BGR format for OpenCV)
CLASS_INFO = {
    0: {"name": "ball", "color": (0, 165, 255)},     # Orange
    1: {"name": "player", "color": (255, 0, 0)},     # Blue
    2: {"name": "rim", "color": (0, 255, 255)},      # Yellow
    3: {"name": "referee", "color": (0, 0, 255)}      # Red
}

PROGRESS_FILE = ".tagging_progress.txt"
WINDOW_NAME = "TagYourMoves - Referee Annotator"

# ========================================================
# 2. HELPER FUNCTIONS
# ========================================================
def update_data_yaml(dataset_dir):
    """Updates data.yaml to reflect 4 classes including Referee."""
    yaml_path = os.path.join(dataset_dir, "data.yaml")
    
    updated_yaml = {
        'path': os.path.abspath(dataset_dir),
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 4,
        'names': {
            0: 'ball',
            1: 'player',
            2: 'rim',
            3: 'referee'
        }
    }
    
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(updated_yaml, f, default_flow_style=False, sort_keys=False)
    print(f"✅ Successfully updated {yaml_path} to 4 classes (added 'referee').")

def collect_image_paths(dataset_dir):
    """Collects all image paths across train, valid, and test splits."""
    images = []
    for split in SPLITS:
        img_dir = os.path.join(dataset_dir, split, "images")
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            images.extend(glob.glob(os.path.join(img_dir, ext)))
    return sorted(images)

def get_label_path(img_path):
    """Finds the corresponding .txt label file for an image."""
    parts = list(Path(img_path).parts)
    # Replace 'images' directory with 'labels'
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
    
    label_path = Path(*parts).with_suffix(".txt")
    return str(label_path)

def read_labels(label_path):
    """Reads YOLO format bboxes: list of [cls_id, x_center, y_center, w, h]."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                boxes.append([cls_id] + coords)
    return boxes

def save_labels(label_path, boxes):
    """Saves boxes back to YOLO txt file."""
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    with open(label_path, 'w', encoding='utf-8') as f:
        for box in boxes:
            cls_id = box[0]
            coords = " ".join([f"{x:.6f}" for x in box[1:]])
            f.write(f"{cls_id} {coords}\n")

def load_progress():
    """Loads the last saved image index."""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            try:
                return int(f.read().strip())
            except ValueError:
                return 0
    return 0

def save_progress(index):
    """Saves current image index to progress file."""
    with open(PROGRESS_FILE, 'w') as f:
        f.write(str(index))

# ========================================================
# 3. INTERACTIVE ANNOTATOR APP
# ========================================================
class RefereeAnnotator:
    def __init__(self, dataset_dir):
        self.dataset_dir = dataset_dir
        self.images = collect_image_paths(dataset_dir)
        if not self.images:
            raise FileNotFoundError(f"No images found in {dataset_dir}")
        
        self.current_idx = load_progress()
        if self.current_idx >= len(self.images):
            self.current_idx = 0
            
        self.current_boxes = []
        self.pixel_boxes = [] # List of tuples: (cls_id, x1, y1, x2, y2)
        self.current_img = None
        
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse_click)

    def load_current_item(self):
        img_path = self.images[self.current_idx]
        label_path = get_label_path(img_path)
        
        self.current_img = cv2.imread(img_path)
        self.current_boxes = read_labels(label_path)
        self.convert_to_pixel_coords()

    def convert_to_pixel_coords(self):
        if self.current_img is None:
            return
        
        h, w, _ = self.current_img.shape
        self.pixel_boxes = []
        
        for box in self.current_boxes:
            cls_id, xc, yc, bw, bh = box
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            self.pixel_boxes.append((cls_id, x1, y1, x2, y2))

    def on_mouse_click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # Check if click landed inside any box (prioritize smaller boxes or last drawn)
            for idx in reversed(range(len(self.pixel_boxes))):
                cls_id, x1, y1, x2, y2 = self.pixel_boxes[idx]
                
                # We only want to toggle between player (1) and referee (3)
                if x1 <= x <= x2 and y1 <= y <= y2:
                    if cls_id == 1:
                        self.current_boxes[idx][0] = 3  # Change to Referee
                    elif cls_id == 3:
                        self.current_boxes[idx][0] = 1  # Revert to Player
                    
                    # Auto-save changes immediately
                    label_path = get_label_path(self.images[self.current_idx])
                    save_labels(label_path, self.current_boxes)
                    
                    self.convert_to_pixel_coords()
                    self.render()
                    break

    def render(self):
        display_img = self.current_img.copy()
        h, w, _ = display_img.shape
        
        img_path = self.images[self.current_idx]
        split = Path(img_path).parts[-3] # train / valid / test
        filename = Path(img_path).name

        # Draw BBoxes
        referee_count = 0
        for cls_id, x1, y1, x2, y2 in self.pixel_boxes:
            info = CLASS_INFO.get(cls_id, {"name": f"cls_{cls_id}", "color": (255, 255, 255)})
            color = info["color"]
            label = info["name"]
            
            if cls_id == 3:
                referee_count += 1

            thickness = 3 if cls_id == 3 else 2
            cv2.rectangle(display_img, (x1, y1), (x2, y2), color, thickness)
            
            # Text background & Label
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.rectangle(display_img, (x1, y1 - text_size[1] - 4), (x1 + text_size[0] + 4, y1), color, -1)
            cv2.putText(display_img, label, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Header Bar Overlay
        header_height = 40
        overlay = display_img.copy()
        cv2.rectangle(overlay, (0, 0), (w, header_height), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, display_img, 0.3, 0, display_img)

        # Header Text
        status_text = f"[{self.current_idx + 1}/{len(self.images)}] {split}/{filename} | Referees in Frame: {referee_count}"
        cv2.putText(display_img, status_text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Footer Help
        footer_text = "[SPACE]: Next | [B]: Previous | [CLICK Player]: Toggle Referee | [ESC]: Save & Exit"
        cv2.putText(display_img, footer_text, (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow(WINDOW_NAME, display_img)

    def run(self):
        update_data_yaml(self.dataset_dir)
        print("\n🚀 TagYourMoves - Referee Annotator Launched!")
        print("--------------------------------------------------")
        print("• Click on any BLUE box (player) to convert to RED (referee).")
        print("• Click RED box to convert back to BLUE.")
        print("• [SPACE] -> Next image | [B] -> Previous image | [ESC] -> Exit\n")

        while True:
            self.load_current_item()
            self.render()

            key = cv2.waitKey(0) & 0xFF
            
            # Space -> Next Image
            if key == 32:
                if self.current_idx < len(self.images) - 1:
                    self.current_idx += 1
                    save_progress(self.current_idx)
                else:
                    print("🎉 Reached the end of the dataset!")
            
            # 'B' or 'b' -> Previous Image
            elif key in (ord('b'), ord('B')):
                if self.current_idx > 0:
                    self.current_idx -= 1
                    save_progress(self.current_idx)
            
            # ESC -> Exit
            elif key == 27:
                save_progress(self.current_idx)
                print(f"💾 Progress saved at image {self.current_idx + 1}/{len(self.images)}. Exiting...")
                break

        cv2.destroyAllWindows()

if __name__ == "__main__":
    annotator = RefereeAnnotator(DATASET_ROOT)
    annotator.run()
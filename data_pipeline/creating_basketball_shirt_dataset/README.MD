# Basketball Shirt Dataset Creator & Segmentation Pipeline 🏀👕

An end-to-end Python pipeline designed to extract game footage, capture targeted player crops, interactively annotate custom polygon masks, and prepare YOLOv8-seg ready datasets for basketball jersey segmentation.

---

## 📁 Project Structure

```text
creating_basketball_shirt_dataset/
├── download_game_video.py         # Module 1: Game video retriever/downloader
├── capture_dataset_frames.py      # Module 2: Player bounding-box crop extractor
├── annotate_jerseys.py            # Module 3: Interactive OpenCV polygon annotator
└── basketball_shirt_dataset/     # Dataset root output directory
    ├── images/                    # Extracted player crop images (.jpg)
    ├── labels/                    # YOLO segmentation polygon labels (.txt)
    ├── .progress.json             # Annotator checkpoint tracker (auto-generated)
    └── data.yaml                  # YOLOv8-seg configuration file
```

---

## ⚙️ Features & Workflow

### 1. Game Video Downloader (`download_game_video.py`)
- Downloads high-resolution basketball game footage directly to local storage.
- Standardizes video inputs to ensure consistent FPS and resolution for frame extraction.

### 2. Player Frame Extractor (`capture_dataset_frames.py`)
- Processes raw video streams and extracts zoomed-in crop images around players.
- Filters out irrelevant background noise, isolating jersey regions for segmentation training.

### 3. Interactive Polygon Annotator (`annotate_jerseys.py`)
- Custom OpenCV interactive GUI tailored for creating high-precision YOLO segmentation labels.
- **Key Capabilities:**
  - **Auto-Skip Completed Items:** Automatically detects existing `.txt` labels and resumes on un-annotated images.
  - **Live Terminal Metrics:** Real-time HUD stats printed in the terminal (`[Progress] Annotated: X/Y | Remaining: Z`).
  - **Cross-Platform & Bilingual Input Handling:** Works seamlessly across English/Hebrew keyboard layouts and uppercase/lowercase keys.
  - **Direct Image Removal (`r` key):** Immediately deletes bad or blurry samples from disk without breaking indexing.
  - **Session Persistence:** Auto-saves checkpoints to avoid progress loss.

---

## 🎮 Keyboard Controls (`annotate_jerseys.py`)

| Action | Key / Mouse | Description |
| :--- | :--- | :--- |
| **Add Vertex** | `Left Click` | Places a new point for the active jersey polygon. |
| **Close Segment** | `Right Click` / `c` | Closes the current polygon segment (Yellow $\rightarrow$ Cyan fill). |
| **New Jersey** | `n` | Finishes current jersey segment and starts a new one on the same frame. |
| **Undo** | `z` | Undoes the last placed vertex (or the last completed polygon if current is empty). |
| **Delete Polygon**| `d` | Deletes the last completed polygon on the current image. |
| **Remove Sample** | `r` | **Deletes image file & label from disk** and advances to the next item. |
| **Save & Next** | `SPACE` / `ENTER` | Exports YOLO format `.txt` label file and advances to next image. |
| **Previous Image**| `b` | Saves current state and returns to the previous frame. |
| **Quit & Save** | `q` / `ESC` | Saves session progress to `.progress.json` and exits gracefully. |

---

## 🚀 Quick Start Guide

### Prerequisites
Make sure you have OpenCV and Numpy installed:
```bash
pip install opencv-python numpy
```

### 1. Download Footage
```bash
python download_game_video.py
```

### 2. Extract Player Crops
```bash
python capture_dataset_frames.py
```

### 3. Annotate Jerseys
```bash
python annotate_jerseys.py
```

---

## 📄 YOLO Label Output Format

All annotations are saved into `basketball_shirt_dataset/labels/<image_name>.txt` following standard normalized YOLO segmentation syntax:

$$\text{<class\_id>} \quad x_1 \quad y_1 \quad x_2 \quad y_2 \quad \dots \quad x_n \quad y_n$$

- **Class ID `0`**: Basketball Jersey / Shirt.
- Coordinates ($x_i, y_i$) are normalized relative to image dimensions ($0.0 - 1.0$).
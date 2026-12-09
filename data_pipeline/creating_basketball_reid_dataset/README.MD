# Basketball Re-ID Dataset Creation Toolchain (`TAGYOURMOVES`)

This directory contains the custom data-collection and annotation utilities used to build a domain-specific basketball player Re-Identification (Re-ID) dataset. The resulting dataset is used for Stage 2 fine-tuning of the `OSNet-x1.0` backbone inside the `player-signature` microservice.

---

## Directory Structure

> **Note:** The `basketball_reid_dataset/` directory is excluded from version control due to its large size. Before running the scripts to reproduce the dataset generation pipeline, ensure the root output directory is created (or let the scripts initialize it automatically) with the following structure:

```text
creating_basketball_reid_dataset/
├── capture_dataset_frames.py       # Interactive manual video frame grabber
├── capture_bulk_frames.py          # Automated interval-based bulk frame extractor
├── unite_players_frames.py         # Interactive player crop labeling & identity grouping tool
├── README.md
└── basketball_reid_dataset/        # [Excluded from Git - Create/Populate locally]
    ├── .capture_progress.json      # Video timestamp checkpoint (milliseconds)
    ├── .reid_progress.json         # Bounding box labeling checkpoint
    ├── raw_frames/                 # Full-size extracted game frames (.jpg)
    └── train/                      # Cropped player images organized by identity
        ├── player_001/
        ├── player_002/
        ├── ...
        └── ignore_trash/           # False positives, referees, or occluded crops
```

---

## Pipeline Overview & Scripts

### 1. `capture_dataset_frames.py` (Interactive Frame Grabber)
Loads a local game video (`game_video.mp4`) and provides an OpenCV player window for manual frame selection. Saves full-resolution frames into `basketball_reid_dataset/raw_frames/` and persists the current video timestamp in `.capture_progress.json`.

* **Usage:**
  ```bash
  python capture_dataset_frames.py
  ```
* **Controls:**
  * `ENTER` / `SPACE` / `f`: Save current full-size frame
  * `p`: Pause / Resume video playback
  * `a` / `d`: Skip backward / forward 5 seconds
  * `+` / `-`: Speed up / slow down playback
  * `q` / `ESC`: Save timestamp checkpoint and exit

---

### 2. `capture_bulk_frames.py` (Automated Bulk Frame Extractor)
Resumes from the last saved timestamp in `basketball_reid_dataset/.capture_progress.json` and automatically extracts **150 full-size frames** spaced by a user-defined interval of `X` seconds.

* **Usage:**
  ```bash
  # Pass interval via CLI flag (e.g., every 2.5 seconds)
  python capture_bulk_frames.py --interval 2.5

  # Or run interactively to enter the interval in the terminal
  python capture_bulk_frames.py
  ```
* **Tip:** To jump directly to a specific timestamp (e.g., minute `09:00` = `540,000 ms`), update `basketball_reid_dataset/.capture_progress.json` before running:
  ```json
  {
    "game_video.mp4": 540000.0
  }
  ```

---

### 3. `unite_players_frames.py` (Interactive Player Identity Labeling Tool)
Iterates through all images in `basketball_reid_dataset/raw_frames/`, queries the running `object-detection` FastAPI microservice to detect player bounding boxes, and allows the user to assign each detected player crop to a dedicated identity folder (`player_001`, `player_002`, etc.) under `basketball_reid_dataset/train/`.

* **Prerequisites:**
  Ensure the `object-detection` microservice is up and reachable before launching the tool:
  ```bash
  docker compose up object-detection
  ```
* **Usage:**
  ```bash
  python unite_players_frames.py
  ```
* **Key Features:**
  * Automatically tracks already-tagged bounding boxes in `.reid_progress.json` to prevent duplicate cropping.
  * Supports creating new player folders on the fly, switching between existing player identities, and routing invalid detections to `ignore_trash/`.

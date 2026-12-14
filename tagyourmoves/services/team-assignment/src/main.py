"""
Main entry point for the team_assignment microservice.

Runs a FastAPI server that handles image and JSON payloads, processes team 
assignments using a shared YOLOv8-seg model, and returns updated Frame data.
"""

import torch
import cv2
import json
from types import SimpleNamespace
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from contract.frame.Frame import Frame
from src.clothing_segmentation import ClothingSegmenter
from src.shirt_extractor import extract_shirt_from_player
from src.team_clustering import assign_teams_to_players
from src.debug_visualizer import save_debug_frame

# Global flag: if True segmentation results will be saved as an image for debug
DEBUG_MODE = False

# Global dictionary to hold the AI model in memory while the server runs
shared_resources = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manages the lifespan of the FastAPI application.

    Loads the custom YOLOv8-seg model into memory once during startup.

    Args:
        app (FastAPI): The FastAPI application instance.
    """
    print("[Startup] Initializing Custom YOLOv8-seg Model...")
    shared_resources["segmenter"] = ClothingSegmenter(model_path="detectors/shirt_segmentation3.pt")

    print(f"[Device Check] Is PyTorch CUDA available? {torch.cuda.is_available()}")
    print(f"[Device Check] Model device: {shared_resources['segmenter'].device}")

    print("[Startup] Server is ready to accept requests.")
    
    yield
    
    print("[Shutdown] Cleaning up resources...")
    shared_resources.clear()


app = FastAPI(title="Team Assignment Microservice", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def process_frame(image: np.ndarray, current_frame: Frame, segmenter: ClothingSegmenter) -> Frame:
    shirt_crops = []
    valid_players = []
    debug_records = []
    img_height, img_width = image.shape[:2]

    for player in current_frame.players:
        p_x1, p_y1 = max(0, int(player.x1)), max(0, int(player.y1))
        p_x2, p_y2 = min(img_width, int(player.x2)), min(img_height, int(player.y2))
        
        player_crop = image[p_y1:p_y2, p_x1:p_x2]
        if player_crop.size == 0:
            continue

        pred_seg = segmenter.get_segmentation_mask(player_crop, conf=0.25)
        shirt_crop = extract_shirt_from_player(player_crop, pred_seg)

        if DEBUG_MODE:
            debug_records.append({
                "player": player,
                "box": (p_x1, p_y1, p_x2, p_y2),
                "pred_seg": pred_seg,
                "isolated_shirt": shirt_crop,
            })

        if pred_seg.size > 0 and cv2.countNonZero(pred_seg) > 0 and shirt_crop.size > 0:
            shirt_crops.append(shirt_crop)
            valid_players.append(player)

    dominant_colors_bgr = assign_teams_to_players(valid_players, shirt_crops)

    if DEBUG_MODE and debug_records:
        for record in debug_records:
            record["dominant_color_bgr"] = dominant_colors_bgr.get(id(record["player"]))

        save_debug_frame(image, debug_records)

    return current_frame


@app.post("/assign-teams")
async def assign_teams_endpoint(
    image: UploadFile = File(...),
    frame_data: str = Form(...)
):
    """Endpoint to process a frame, assign teams, and return updated data."""
    try:
        frame_dict = json.loads(frame_data)

        if "players" in frame_dict:
            frame_dict["players"] = [SimpleNamespace(**p) for p in frame_dict["players"]]    
        current_frame = Frame(**frame_dict)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid frame JSON data: {e}")

    try:
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

    segmenter = shared_resources["segmenter"]
    updated_frame = process_frame(img, current_frame, segmenter)

    return updated_frame
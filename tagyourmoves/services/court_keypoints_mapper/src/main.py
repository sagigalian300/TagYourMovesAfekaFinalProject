"""FastAPI entry point for the standalone court keypoints mapper."""

import cv2
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.court_mapper import CourtMapper

shared_resources = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads the court pose model once during application startup.

    Args:
        app (FastAPI): The running application.
    """
    shared_resources["mapper"] = CourtMapper()
    yield
    shared_resources.clear()


app = FastAPI(title="Court Keypoints Mapper Microservice", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/map")
async def map_court_endpoint(
    image: UploadFile = File(...),
    frame_number: int = Form(...),
    timestamp_ms: float = Form(...),
    camera_mode: str = Form("moving"),
    conf_threshold: float = Form(0.5),
    frame_stride: int = Form(1),
):
    """Decodes an uploaded frame and returns its NBA court mapping.

    Args:
        image (UploadFile): Binary image payload.
        frame_number (int): Sequential index of the frame.
        timestamp_ms (float): Milliseconds from the start of the video.
        camera_mode (str): Either ``moving`` or ``static``.
        conf_threshold (float): Minimum keypoint confidence.
        frame_stride (int): Inference cadence in frames.

    Returns:
        dict: Serialized CourtMapping contract.

    Raises:
        HTTPException: If the mapper is unavailable or image decoding fails.
    """
    mapper = shared_resources.get("mapper")
    if mapper is None:
        raise HTTPException(status_code=500, detail="Court mapper is not initialized.")
    try:
        contents = await image.read()
        encoded = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode image.")
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {error}")

    mapping = mapper.process_frame(
        frame,
        frame_number,
        timestamp_ms,
        camera_mode=camera_mode,
        conf_threshold=conf_threshold,
        frame_stride=frame_stride,
    )
    return mapping.to_dict()

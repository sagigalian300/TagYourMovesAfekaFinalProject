"""
Module for object detection using YOLO.
"""

from typing import List, Optional
import numpy as np
import torch
from ultralytics import YOLO

from contract.frame.Frame import Frame
from contract.ball.Ball import Ball
from contract.player.Player import Player
from contract.rim.Rim import Rim
from contract.referee.Referee import Referee


class ObjectDetector:
    """
    Handles loading the YOLO model and running inference on images to extract
    detected objects (Ball, Players, Rims, and Referees).
    """

    # Class IDs based on the trained model
    CLASS_BALL = 0
    CLASS_PLAYER = 1
    CLASS_RIM = 2
    CLASS_REFEREE = 3

    def __init__(self, model_path: str):
        """
        Initializes the ObjectDetector and loads the YOLO model.

        Args:
            model_path (str): The file path to the YOLO model weights (.pt file).
        """
        self.model = YOLO(model_path)

        # Check device and move model to GPU when available
        if torch.cuda.is_available():
            self.model.to("cuda")
            print(f"\n[Device Check] SUCCESS! YOLO is now forced on: {self.model.device}\n")
        else:
            print("\n[Device Check] ERROR: PyTorch does NOT see the GPU (CUDA not available).\n")

    def detect(self, image: np.ndarray, frame_number: int, timestamp_ms: float) -> Frame:
        """
        Runs object detection on a single image and maps the results to a Frame object.

        Args:
            image (np.ndarray): The raw image array (BGR format) to process.
            frame_number (int): The sequential index of the frame.
            timestamp_ms (float): Time in milliseconds from the start of the video.

        Returns:
            Frame: A Frame object containing the detected ball, players, rims, and referees.
        """
        # Run inference - iou (boxes with this iou will be counted as the same)
        results = self.model(image, conf=0.51, iou=0.45, verbose=False, agnostic_nms=True)

        best_ball: Optional[Ball] = None
        players: List[Player] = []
        rims: List[Rim] = []
        referees: List[Referee] = []

        if results and len(results) > 0:
            boxes = results[0].boxes
            for box in boxes:
                # Extract box coordinates and metadata
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])

                if class_id == self.CLASS_BALL:
                    # If multiple balls are detected, keep the one with the highest confidence
                    if best_ball is None or confidence > best_ball.confidence:
                        best_ball = Ball(confidence, x1, y1, x2, y2)

                elif class_id == self.CLASS_PLAYER:
                    players.append(Player(confidence, x1, y1, x2, y2))

                elif class_id == self.CLASS_RIM:
                    rims.append(Rim(confidence, x1, y1, x2, y2))

                elif class_id == self.CLASS_REFEREE:
                    referees.append(Referee(confidence, x1, y1, x2, y2))

        return Frame(
            frame_number=frame_number,
            timestamp_ms=timestamp_ms,
            ball=best_ball,
            rims=rims,
            players=players,
            referees=referees,
        )
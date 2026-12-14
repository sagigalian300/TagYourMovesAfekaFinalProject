"""
Module for semantic segmentation of basketball jerseys using custom YOLOv8-seg.
"""

import cv2
import torch
import numpy as np
from ultralytics import YOLO


class ClothingSegmenter:
    """Handles the semantic segmentation of players using fine-tuned YOLOv8-seg.

    Loads the fine-tuned YOLO model once upon initialization and provides 
    methods to retrieve binary segmentation masks for jersey region extraction.
    """

    def __init__(self, model_path: str = "detectors/shirt_segmentation.pt"):
        """Initializes the YOLO segmentation model."""
        print(f"[ClothingSegmenter] Loading custom YOLO model from '{model_path}'...")
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(model_path)
        print(f"[ClothingSegmenter] Model loaded successfully on device: {self.device}.")

    def get_segmentation_mask(self, player_crop: np.ndarray, conf: float = 0.15) -> np.ndarray:
        """Runs inference on player crop and returns a binary 2D mask of the jersey.

        Args:
            player_crop (np.ndarray): The cropped BGR image of the person.
            conf (float): Minimum confidence threshold for detection.

        Returns:
            np.ndarray: A 2D uint8 binary mask (0 or 255) matching player_crop (H, W).
                Returns an empty array if no jersey is detected or input is invalid.
        """
        if player_crop is None or player_crop.size == 0:
            return np.array([])

        h, w = player_crop.shape[:2]
        
        results = self.model.predict(source=player_crop, conf=conf, device=self.device, verbose=False)

        if not results or len(results) == 0 or results[0].masks is None:
            return np.zeros((h, w), dtype=np.uint8)

        masks_data = results[0].masks.data.cpu().numpy()
        if len(masks_data) == 0:
            return np.zeros((h, w), dtype=np.uint8)

        combined_mask = np.sum(masks_data, axis=0) > 0
        binary_mask = (combined_mask * 255).astype(np.uint8)

        if binary_mask.shape[:2] != (h, w):
            binary_mask = cv2.resize(binary_mask, (w, h), interpolation=cv2.INTER_NEAREST)

        return binary_mask
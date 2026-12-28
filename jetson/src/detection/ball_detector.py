"""Ball detection with the project's YOLO model."""

from typing import List

import numpy as np
from ultralytics import YOLO

from contract.ball.Ball import Ball


class BallDetector:
    """Finds basketballs in a single image.

    The model also knows players and rims. They are filtered out here, because the Jetson only
    follows the ball and the other services detect the rest from the recording.

    Attributes:
        model (YOLO): The loaded model.
        image_size (int): Resolution the model runs at.
        confidence_threshold (float): Minimum confidence of a returned ball.
        ball_class_id (int): Index of the ball class in the model.
    """

    BALL_CLASS_NAME = "ball"

    def __init__(self, model_path: str, image_size: int, confidence_threshold: float):
        """Loads the model.

        The resolution and threshold have no defaults on purpose: the right values aren't known
        until they are measured in stages 1 and 6 of the work plan.

        Args:
            model_path (str): Path of the weights: .pt on the PC, or .engine (TensorRT) on the
                Jetson. An .engine file only runs at the resolution it was exported with.
            image_size (int): Resolution the model runs at.
            confidence_threshold (float): Minimum confidence of a returned ball, from 0 to 1.

        Raises:
            ValueError: If the model has no ball class.
        """
        # The task is stored in .pt files but can't be read from exported ones
        self.model: YOLO = YOLO(model_path, task="detect")
        self.image_size: int = image_size
        self.confidence_threshold: float = confidence_threshold

        # Looked up by name, because a retrained model may order its classes differently and a
        # hard-coded index would then silently follow players
        ball_ids = [index for index, name in self.model.names.items() if name == self.BALL_CLASS_NAME]
        if not ball_ids:
            raise ValueError(f"Model '{model_path}' has no '{self.BALL_CLASS_NAME}' class")
        self.ball_class_id: int = ball_ids[0]

    def detect(self, image: np.ndarray) -> List[Ball]:
        """Finds every ball candidate in an image.

        All candidates are returned, not only the most confident one, so the tracker can prefer
        the one that fits the ball's path over a more confident false detection.

        Args:
            image (np.ndarray): BGR image.

        Returns:
            List[Ball]: Ball candidates, most confident first. Empty if there are none.
        """
        result = self.model(
            image,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            classes=[self.ball_class_id],
            verbose=False,
        )[0]

        balls = [
            Ball(float(box.conf[0]), *(float(value) for value in box.xyxy[0]))
            for box in result.boxes
        ]
        return sorted(balls, key=lambda ball: ball.confidence, reverse=True)

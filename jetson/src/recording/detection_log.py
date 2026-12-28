"""The ball positions that are passed on with the recorded video."""

import json
import threading
from typing import Dict, Optional

from contract.ball.Ball import Ball
from contract.frame.Frame import Frame


class DetectionLog:
    """Collects one entry per recorded frame and saves them as JSON.

    Every recorded frame gets an entry, including frames the detector skipped, because the
    ball-move-repair service requires the complete list of frames.

    Only detected balls are stored. A predicted position must never be added: that service trusts
    every ball it receives and fills the missing ones itself, with better information.

    Attributes:
        output_path (str): Path of the JSON file.
    """

    def __init__(self, output_path: str):
        """Initializes an empty log.

        Args:
            output_path (str): Path of the JSON file.
        """
        self.output_path: str = output_path
        self._frames: Dict[int, Frame] = {}
        # Frames are added by the capture thread and balls by the detection thread
        self._lock: threading.Lock = threading.Lock()

    def add_frame(self, frame_number: int, timestamp_ms: float) -> None:
        """Adds a recorded frame, without a ball for now.

        Args:
            frame_number (int): Index of the frame in the recorded video.
            timestamp_ms (float): Time from the start of the recording, in milliseconds.
        """
        with self._lock:
            self._frames[frame_number] = Frame(frame_number, timestamp_ms)

    def set_ball(self, frame_number: int, ball: Ball) -> None:
        """Stores the ball that was detected in a frame.

        Args:
            frame_number (int): Index of a frame that was already added.
            ball (Ball): The detected ball.

        Raises:
            KeyError: If the frame wasn't added first.
        """
        with self._lock:
            self._frames[frame_number].ball = ball

    def save(self) -> None:
        """Writes all frames to the JSON file, in order."""
        with self._lock:
            frames = [self._to_dict(self._frames[number]) for number in sorted(self._frames)]
        with open(self.output_path, "w", encoding="utf-8") as file:
            json.dump(frames, file)

    @staticmethod
    def _to_dict(frame: Frame) -> Dict[str, object]:
        """Converts a frame to the JSON structure used by the other services.

        Args:
            frame (Frame): The frame to convert.

        Returns:
            Dict[str, object]: The frame's fields. The lists stay empty, because the Jetson
                doesn't detect players, rims or referees.
        """
        ball: Optional[Ball] = frame.ball
        return {**vars(frame), "ball": vars(ball) if ball is not None else None}

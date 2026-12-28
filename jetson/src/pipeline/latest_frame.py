"""Hand-over of frames from the capture thread to the detection thread."""

import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class CapturedFrame:
    """A recorded frame, with what was known when it was captured.

    Attributes:
        frame_number (int): Index of the frame in the recorded video.
        capture_time_s (float): Capture time in seconds, on the time.monotonic() clock.
        camera_pan_deg (float): Motor angle at capture time.
        image (np.ndarray): BGR image. Shared between threads, so it must not be changed.
    """

    frame_number: int
    capture_time_s: float
    camera_pan_deg: float
    image: np.ndarray


class LatestFrame:
    """Holds only the newest frame.

    A queue would let a slow detector fall further and further behind, and the camera would turn
    to where the ball used to be. Here old frames are replaced, so the delay never accumulates.

    Attributes:
        skipped_count (int): Frames that were replaced before the detector took them.
    """

    def __init__(self):
        """Initializes an empty holder."""
        self.skipped_count: int = 0
        self._frame: Optional[CapturedFrame] = None
        self._closed: bool = False
        self._condition: threading.Condition = threading.Condition()

    def put(self, frame: CapturedFrame) -> None:
        """Replaces the held frame.

        Args:
            frame (CapturedFrame): The newest frame.
        """
        with self._condition:
            if self._frame is not None:
                self.skipped_count += 1
            self._frame = frame
            self._condition.notify()

    def take(self) -> Optional[CapturedFrame]:
        """Waits for a frame that wasn't taken yet and removes it.

        Returns:
            Optional[CapturedFrame]: The newest frame, or None once closed and empty.
        """
        with self._condition:
            self._condition.wait_for(lambda: self._frame is not None or self._closed)
            frame, self._frame = self._frame, None
            return frame

    def close(self) -> None:
        """Signals that no more frames will come, which releases a waiting take()."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

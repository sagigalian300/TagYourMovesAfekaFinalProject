"""A camera replacement that plays a video file, for development without the Jetson."""

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from jetson.src.camera.camera import Camera


class VideoFileCamera(Camera):
    """Plays a video file at its real speed, as if it were a live camera.

    Attributes:
        video_path (str): Path of the video file.
    """

    def __init__(self, video_path: str):
        """Initializes the camera without opening the file.

        Args:
            video_path (str): Path of the video file.
        """
        self.video_path: str = video_path
        self._capture: Optional[cv2.VideoCapture] = None
        self._fps: float = 0.0
        self._frame_size: Tuple[int, int] = (0, 0)
        self._start_time_s: Optional[float] = None
        self._frames_read: int = 0

    def open(self) -> None:
        """Opens the video file and reads its properties.

        Raises:
            RuntimeError: If the file can't be opened or has no valid frame rate.
        """
        capture = cv2.VideoCapture(self.video_path)
        fps = capture.get(cv2.CAP_PROP_FPS)
        # OpenCV doesn't raise on a bad file. Git LFS pointers are a likely case in this
        # repository: they have an .mp4 name but contain only a few lines of text.
        if not capture.isOpened() or fps <= 0:
            capture.release()
            raise RuntimeError(
                f"Can't open video '{self.video_path}'. If it is a Git LFS pointer, run 'git lfs pull'."
            )

        self._capture = capture
        self._fps = fps
        self._frame_size = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._start_time_s = None
        self._frames_read = 0

    def read(self) -> Optional[Tuple[np.ndarray, float]]:
        """Returns the next frame once its time in the video has come.

        Returns:
            Optional[Tuple[np.ndarray, float]]: The BGR image and its capture time in seconds,
                or None at the end of the video.

        Raises:
            RuntimeError: If the camera isn't open.
        """
        if self._capture is None:
            raise RuntimeError("Camera is not open")

        success, image = self._capture.read()
        if not success:
            return None

        # The clock starts at the first frame, not in open(), so slow setup between the two
        # doesn't make the first frames arrive in a burst
        if self._start_time_s is None:
            self._start_time_s = time.monotonic()

        # Waiting for an absolute due time, rather than sleeping 1/fps after each frame, keeps
        # decoding time from accumulating into drift
        due_time_s = self._start_time_s + self._frames_read / self._fps
        self._frames_read += 1
        time.sleep(max(0.0, due_time_s - time.monotonic()))
        return image, due_time_s

    def close(self) -> None:
        """Closes the video file. Safe to call more than once."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    @property
    def fps(self) -> float:
        """float: Frame rate of the video."""
        return self._fps

    @property
    def frame_size(self) -> Tuple[int, int]:
        """Tuple[int, int]: Frame width and height in pixels."""
        return self._frame_size

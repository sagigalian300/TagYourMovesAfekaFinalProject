"""Recording of the video in the background."""

import queue
import threading
from typing import Optional, Tuple

import cv2
import numpy as np


class VideoRecorder:
    """Writes frames to a video file on its own thread.

    Encoding on the capture thread would delay the camera whenever a frame takes long to encode,
    and frames would be missed.

    OpenCV encodes on the CPU. If that is too heavy on the Jetson (stage 6 of the work plan),
    only this class needs to be replaced.

    Attributes:
        output_path (str): Path of the video file.
    """

    # mp4v is included in the standard OpenCV packages; H.264 often isn't
    _CODEC = "mp4v"

    def __init__(self, output_path: str, max_queued_frames: int = 60):
        """Initializes the recorder without creating the file.

        Args:
            output_path (str): Path of the video file.
            max_queued_frames (int, optional): Frames that may wait for encoding. Raw 1080p
                frames take about 6 MB each, so 60 is about 370 MB. Defaults to 60.
        """
        self.output_path: str = output_path
        # Bounded, because an encoder that is too slow would otherwise fill the memory that the
        # Jetson shares between CPU and GPU
        self._queue: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=max_queued_frames)
        self._writer: Optional[cv2.VideoWriter] = None
        self._thread: Optional[threading.Thread] = None

    def start(self, fps: float, frame_size: Tuple[int, int]) -> None:
        """Creates the file and starts the writing thread.

        Args:
            fps (float): Frame rate written to the file.
            frame_size (Tuple[int, int]): Frame width and height in pixels.

        Raises:
            RuntimeError: If the file can't be created.
        """
        writer = cv2.VideoWriter(self.output_path, cv2.VideoWriter_fourcc(*self._CODEC), fps, frame_size)
        # OpenCV ignores writes to a file that failed to open, so without this check a whole
        # game could be "recorded" into nothing
        if not writer.isOpened():
            raise RuntimeError(f"Can't create video '{self.output_path}'")

        self._writer = writer
        self._thread = threading.Thread(target=self._write_frames, name="video-recorder")
        self._thread.start()

    def submit(self, image: np.ndarray) -> bool:
        """Adds a frame to the recording without waiting.

        Args:
            image (np.ndarray): BGR image. It must not be changed afterwards.

        Returns:
            bool: True if the frame will be recorded, False if the encoder is too far behind.
        """
        try:
            self._queue.put_nowait(image)
            return True
        except queue.Full:
            return False

    def stop(self) -> None:
        """Writes the frames that are still waiting and closes the file."""
        if self._thread is None:
            return
        # None marks the end. It goes in after the waiting frames, so none of them is lost.
        self._queue.put(None)
        self._thread.join()
        self._thread = None
        self._writer.release()

    def _write_frames(self) -> None:
        """Writes queued frames until the end marker arrives."""
        while (image := self._queue.get()) is not None:
            self._writer.write(image)

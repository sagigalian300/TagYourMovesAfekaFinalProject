"""The camera interface shared by the PC and Jetson versions."""

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np


class Camera(ABC):
    """A source of video frames.

    The rest of the code depends only on this interface, so moving from a video file on the PC
    to the real camera on the Jetson means adding one subclass and changing nothing else.
    """

    @abstractmethod
    def open(self) -> None:
        """Connects to the source. Must be called before anything else.

        Raises:
            RuntimeError: If the source can't be opened.
        """

    @abstractmethod
    def read(self) -> Optional[Tuple[np.ndarray, float]]:
        """Waits for the next frame.

        Returns:
            Optional[Tuple[np.ndarray, float]]: The BGR image and its capture time in seconds,
                on the time.monotonic() clock. None when the source has ended.
        """

    @abstractmethod
    def close(self) -> None:
        """Releases the source. Safe to call more than once."""

    @property
    @abstractmethod
    def fps(self) -> float:
        """float: Nominal frames per second. Valid only after open()."""

    @property
    @abstractmethod
    def frame_size(self) -> Tuple[int, int]:
        """Tuple[int, int]: Frame width and height in pixels. Valid only after open()."""

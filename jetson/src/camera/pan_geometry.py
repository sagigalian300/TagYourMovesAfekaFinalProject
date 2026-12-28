"""Conversion from pixels to directions in the real world."""

import math
from typing import Tuple


class PanGeometry:
    """Converts a pixel position into a direction that doesn't depend on where the camera points.

    When the camera turns, every pixel moves, even for a ball that is standing still. Adding the
    motor's angle removes that movement, so the tracker sees only the ball's own motion.

    The model is a pinhole camera without lens distortion, and it treats vertical angles as
    unaffected by panning. Both are approximations to check during calibration.

    Attributes:
        frame_size (Tuple[int, int]): Frame width and height in pixels.
        focal_length_px (float): Focal length in pixels.
    """

    def __init__(self, frame_size: Tuple[int, int], horizontal_fov_deg: float):
        """Initializes the geometry of one camera.

        Args:
            frame_size (Tuple[int, int]): Frame width and height in pixels.
            horizontal_fov_deg (float): Horizontal field of view of the camera, in degrees.

        Raises:
            ValueError: If the field of view isn't between 0 and 180 degrees.
        """
        # The pinhole formula has no meaning at 180 degrees or more
        if not 0 < horizontal_fov_deg < 180:
            raise ValueError("horizontal_fov_deg must be between 0 and 180")

        self.frame_size: Tuple[int, int] = frame_size
        self.focal_length_px: float = (frame_size[0] / 2) / math.tan(math.radians(horizontal_fov_deg) / 2)

    def pixel_to_direction(self, x: float, y: float, camera_pan_deg: float) -> Tuple[float, float]:
        """Converts a pixel to a direction.

        Args:
            x (float): Horizontal pixel position.
            y (float): Vertical pixel position.
            camera_pan_deg (float): Motor angle at the moment the frame was captured.

        Returns:
            Tuple[float, float]: Pan angle (right is positive) and tilt angle (up is positive),
                in degrees.
        """
        # atan, not a fixed degrees-per-pixel ratio: that ratio changes toward the frame edges,
        # which is where the ball is when the camera has to catch up
        width, height = self.frame_size
        pan = math.degrees(math.atan((x - width / 2) / self.focal_length_px))
        tilt = math.degrees(math.atan((height / 2 - y) / self.focal_length_px))
        return camera_pan_deg + pan, tilt

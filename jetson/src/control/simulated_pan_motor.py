"""A motor replacement for development without hardware."""

import threading

from jetson.src.control.pan_motor import PanMotor


class SimulatedPanMotor(PanMotor):
    """A perfect motor that reaches every target immediately.

    It has no delay or inertia, so results with it are better than a real motor will give. Both
    are added in stage 4 of the work plan.
    """

    def __init__(self, start_angle_deg: float = 0.0):
        """Initializes the motor.

        Args:
            start_angle_deg (float, optional): Initial angle in degrees. Defaults to 0.0.
        """
        self._angle_deg: float = start_angle_deg
        self._lock: threading.Lock = threading.Lock()

    def start(self) -> None:
        """Does nothing, since there is no hardware to connect to."""

    def move_to(self, angle_deg: float) -> None:
        """Jumps to the target angle.

        Args:
            angle_deg (float): Target angle in degrees.
        """
        with self._lock:
            self._angle_deg = angle_deg

    def get_angle_deg(self) -> float:
        """Returns the current angle.

        Returns:
            float: The last target angle, in degrees.
        """
        with self._lock:
            return self._angle_deg

    def stop(self) -> None:
        """Does nothing, since the simulated motor never keeps moving."""

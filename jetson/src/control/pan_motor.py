"""The interface of the motor that turns the camera."""

from abc import ABC, abstractmethod


class PanMotor(ABC):
    """A motor that turns the camera left and right.

    Commands are target angles, because both servo and stepper motors can follow them and the
    motor hasn't been chosen yet. Right is positive, and 0 is the center of the motor's range.

    The angle is read by the capture thread while the detection thread sends commands, so
    implementations must be thread-safe. The implementation for the real motor must also stop it
    by itself when commands stop arriving, in case the program freezes.
    """

    @abstractmethod
    def start(self) -> None:
        """Connects to the motor.

        Raises:
            RuntimeError: If the motor can't be reached.
        """

    @abstractmethod
    def move_to(self, angle_deg: float) -> None:
        """Sets the target angle and returns without waiting for the movement.

        Args:
            angle_deg (float): Target angle in degrees.
        """

    @abstractmethod
    def get_angle_deg(self) -> float:
        """Returns where the camera points now.

        Returns:
            float: The measured angle in degrees, or the best estimate if the motor has no sensor.
        """

    @abstractmethod
    def stop(self) -> None:
        """Stops the movement and disconnects. Safe to call more than once."""

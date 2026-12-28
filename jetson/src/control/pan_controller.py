"""The decision of where the camera should point."""

from typing import Optional

from jetson.src.tracking.ball_tracker import BallTrack, TrackState


class PanController:
    """Turns the ball's position into smooth target angles for the motor.

    It limits speed and acceleration, so the video stays watchable and the tripod doesn't shake.

    Attributes:
        min_angle_deg (float): Leftmost allowed angle.
        max_angle_deg (float): Rightmost allowed angle.
        max_speed_deg_s (float): Highest turning speed.
        max_acceleration_deg_s2 (float): Highest change of speed.
        dead_zone_deg (float): Ball offset from the center that causes no movement.
        gain (float): Turning speed per degree of offset, in 1/s.
    """

    def __init__(
        self,
        min_angle_deg: float,
        max_angle_deg: float,
        max_speed_deg_s: float,
        max_acceleration_deg_s2: float,
        dead_zone_deg: float,
        gain: float,
    ):
        """Initializes the controller.

        There are no defaults, because safe values depend on a motor that hasn't been chosen yet.

        Args:
            min_angle_deg (float): Leftmost allowed angle.
            max_angle_deg (float): Rightmost allowed angle.
            max_speed_deg_s (float): Highest turning speed.
            max_acceleration_deg_s2 (float): Highest change of speed.
            dead_zone_deg (float): Ball offset from the center that causes no movement.
            gain (float): Turning speed per degree of offset, in 1/s.

        Raises:
            ValueError: If the smallest angle isn't below the largest one.
        """
        # Swapped limits would make the clamp below send the camera straight to one end
        if min_angle_deg >= max_angle_deg:
            raise ValueError("min_angle_deg must be smaller than max_angle_deg")

        self.min_angle_deg: float = min_angle_deg
        self.max_angle_deg: float = max_angle_deg
        self.max_speed_deg_s: float = max_speed_deg_s
        self.max_acceleration_deg_s2: float = max_acceleration_deg_s2
        self.dead_zone_deg: float = dead_zone_deg
        self.gain: float = gain

        self._target_deg: float = 0.0
        self._speed_deg_s: float = 0.0
        self._last_time_s: Optional[float] = None

    def update(self, track: BallTrack, motor_angle_deg: float, time_s: float) -> float:
        """Calculates the next target angle.

        Args:
            track (BallTrack): The ball's current state.
            motor_angle_deg (float): Where the camera points now. Used only on the first call.
            time_s (float): Current time in seconds.

        Returns:
            float: Target angle for the motor, in degrees.
        """
        # Start from the camera's real position, so the first command isn't a sudden jump
        if self._last_time_s is None:
            self._target_deg = motor_angle_deg
            self._last_time_s = time_s
        elapsed_s = time_s - self._last_time_s
        self._last_time_s = time_s

        # Limiting the change of speed also makes the camera slow down gradually when the ball
        # is lost, instead of stopping with a jerk
        max_change = self.max_acceleration_deg_s2 * elapsed_s
        change = self._wanted_speed(track) - self._speed_deg_s
        self._speed_deg_s += max(-max_change, min(max_change, change))

        # Continue from the previous target and not from the measured angle: a motor that lags
        # behind would otherwise keep pulling the target back and never reach full speed
        target = self._target_deg + self._speed_deg_s * elapsed_s
        self._target_deg = max(self.min_angle_deg, min(self.max_angle_deg, target))

        # Forget the speed at the end of the range, or the camera would have to "brake" in place
        # before it could turn back
        if self._target_deg != target:
            self._speed_deg_s = 0.0
        return self._target_deg

    def _wanted_speed(self, track: BallTrack) -> float:
        """Calculates the speed that would bring the ball back to the center.

        Args:
            track (BallTrack): The ball's current state.

        Returns:
            float: Wanted speed in degrees per second, before the acceleration limit.
        """
        # With no position to follow, standing still is safer than searching: the ball usually
        # reappears near the place where it was lost
        if track.state is TrackState.LOST or track.direction_deg is None:
            return 0.0

        offset = track.direction_deg[0] - self._target_deg
        if abs(offset) <= self.dead_zone_deg:
            return 0.0

        # Measured from the edge of the dead zone, so the speed grows from 0 and doesn't jump
        # when the ball crosses the edge
        beyond_edge = offset - self.dead_zone_deg if offset > 0 else offset + self.dead_zone_deg
        return max(-self.max_speed_deg_s, min(self.max_speed_deg_s, self.gain * beyond_edge))

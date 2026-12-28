"""Real-time tracking of the ball between detections."""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np


class TrackState(Enum):
    """How much is known about the ball right now.

    Attributes:
        TRACKING: The ball was detected in the current frame.
        PREDICTING: The ball is missing for a short time and its position is estimated.
        LOST: The ball is missing for too long, so there is no usable position.
    """

    TRACKING = "tracking"
    PREDICTING = "predicting"
    LOST = "lost"


@dataclass(frozen=True)
class BallTrack:
    """The tracker's answer for one frame.

    Attributes:
        state (TrackState): How much is known about the ball.
        direction_deg (Optional[Tuple[float, float]]): Pan and tilt of the ball in degrees, or
            None when the ball is lost.
        matched_index (Optional[int]): Index of the candidate accepted as the ball, or None if
            no candidate was accepted.
    """

    state: TrackState
    direction_deg: Optional[Tuple[float, float]] = None
    matched_index: Optional[int] = None


class BallTracker:
    """Follows one ball with a constant-velocity Kalman filter.

    Works on directions in degrees rather than pixels, so camera movement doesn't look like ball
    movement. It uses only past frames; filling gaps with future frames is done after the
    recording by the ball-move-repair service.

    The default values are starting points that haven't been tuned yet (stage 2 of the work plan).

    Attributes:
        max_prediction_s (float): Time without a detection after which the ball is lost.
        max_speed_deg_s (float): Fastest plausible ball movement.
        gate_margin_deg (float): Distance always allowed between prediction and detection.
        measurement_noise_deg (float): Expected detection error (standard deviation).
        acceleration_noise_deg_s2 (float): Expected ball acceleration (standard deviation).
    """

    # The detector gives a position but no velocity, so the first velocity is a guess of 0 with
    # an uncertainty large enough for the next detections to override it
    _INITIAL_SPEED_STD_DEG_S = 100.0

    def __init__(
        self,
        max_prediction_s: float = 0.5,
        max_speed_deg_s: float = 120.0,
        gate_margin_deg: float = 3.0,
        measurement_noise_deg: float = 0.3,
        acceleration_noise_deg_s2: float = 200.0,
    ):
        """Initializes a tracker that has no ball yet.

        Args:
            max_prediction_s (float, optional): Time without a detection after which the ball is
                lost. Defaults to 0.5.
            max_speed_deg_s (float, optional): Fastest plausible ball movement. Defaults to 120.0.
            gate_margin_deg (float, optional): Distance always allowed between prediction and
                detection. Defaults to 3.0.
            measurement_noise_deg (float, optional): Expected detection error. Defaults to 0.3.
            acceleration_noise_deg_s2 (float, optional): Expected ball acceleration. Defaults to
                200.0.
        """
        self.max_prediction_s: float = max_prediction_s
        self.max_speed_deg_s: float = max_speed_deg_s
        self.gate_margin_deg: float = gate_margin_deg
        self.measurement_noise_deg: float = measurement_noise_deg
        self.acceleration_noise_deg_s2: float = acceleration_noise_deg_s2

        # State is [pan, tilt, pan speed, tilt speed]; None means the ball is lost
        self._state: Optional[np.ndarray] = None
        self._covariance: np.ndarray = np.eye(4)
        self._last_update_s: float = 0.0
        self._last_detection_s: float = 0.0

    def update(self, candidates_deg: List[Tuple[float, float]], time_s: float) -> BallTrack:
        """Advances the track to a new frame.

        Must also be called for frames without candidates, so the prediction can advance and
        eventually expire.

        Args:
            candidates_deg (List[Tuple[float, float]]): Pan and tilt of each detected ball, most
                confident first.
            time_s (float): Capture time of the frame in seconds.

        Returns:
            BallTrack: The ball's state in this frame.
        """
        # Expire before matching: after a long gap the old path says nothing about where the
        # ball is, and it would only reject the correct detection
        if self._state is not None and time_s - self._last_detection_s > self.max_prediction_s:
            self._state = None

        if self._state is None:
            if not candidates_deg:
                return BallTrack(TrackState.LOST)
            # With no path to compare to, confidence is the only thing to choose by
            self._start(candidates_deg[0], time_s)
            return BallTrack(TrackState.TRACKING, candidates_deg[0], matched_index=0)

        self._predict(time_s - self._last_update_s)
        self._last_update_s = time_s

        matched_index = self._match(candidates_deg, time_s)
        if matched_index is None:
            return BallTrack(TrackState.PREDICTING, self._direction())

        self._correct(candidates_deg[matched_index])
        self._last_detection_s = time_s
        return BallTrack(TrackState.TRACKING, self._direction(), matched_index)

    def _start(self, direction_deg: Tuple[float, float], time_s: float) -> None:
        """Starts a new track from a single detection.

        Args:
            direction_deg (Tuple[float, float]): Pan and tilt of the ball.
            time_s (float): Capture time in seconds.
        """
        self._state = np.array([*direction_deg, 0.0, 0.0])
        self._covariance = np.diag(
            [self.measurement_noise_deg**2] * 2 + [self._INITIAL_SPEED_STD_DEG_S**2] * 2
        )
        self._last_update_s = time_s
        self._last_detection_s = time_s

    def _predict(self, elapsed_s: float) -> None:
        """Moves the state forward in time.

        Args:
            elapsed_s (float): Time since the previous update, in seconds.
        """
        # The matrices are rebuilt from the real elapsed time each call, because the detector
        # skips frames and the time between updates isn't constant
        transition = np.eye(4)
        transition[0, 2] = transition[1, 3] = elapsed_s

        # How a random acceleration spreads into position and speed, for each axis separately
        effect = np.array([
            [elapsed_s**2 / 2, 0],
            [0, elapsed_s**2 / 2],
            [elapsed_s, 0],
            [0, elapsed_s],
        ])
        process_noise = effect @ effect.T * self.acceleration_noise_deg_s2**2

        self._state = transition @ self._state
        self._covariance = transition @ self._covariance @ transition.T + process_noise

    def _match(self, candidates_deg: List[Tuple[float, float]], time_s: float) -> Optional[int]:
        """Picks the candidate closest to the predicted position.

        Args:
            candidates_deg (List[Tuple[float, float]]): Pan and tilt of each candidate.
            time_s (float): Capture time in seconds.

        Returns:
            Optional[int]: Index of the chosen candidate, or None if all are too far away.
        """
        if not candidates_deg:
            return None

        # The allowed distance grows while the ball is missing, since the prediction gets worse.
        # A physical speed limit was preferred over a statistical gate because it can be checked
        # against real footage.
        allowed = self.gate_margin_deg + self.max_speed_deg_s * (time_s - self._last_detection_s)
        distances = np.linalg.norm(np.array(candidates_deg) - self._state[:2], axis=1)
        nearest = int(np.argmin(distances))
        return nearest if distances[nearest] <= allowed else None

    def _correct(self, measured_deg: Tuple[float, float]) -> None:
        """Corrects the predicted state with a detection.

        Args:
            measured_deg (Tuple[float, float]): Pan and tilt of the accepted detection.
        """
        # Position is the first two state values, so the usual measurement matrix reduces to
        # taking the matching rows and columns
        innovation = np.array(measured_deg) - self._state[:2]
        innovation_covariance = self._covariance[:2, :2] + np.eye(2) * self.measurement_noise_deg**2
        gain = self._covariance[:, :2] @ np.linalg.inv(innovation_covariance)
        self._state = self._state + gain @ innovation
        self._covariance = self._covariance - gain @ self._covariance[:2, :]

    def _direction(self) -> Tuple[float, float]:
        """Returns the current estimated direction.

        Returns:
            Tuple[float, float]: Pan and tilt in degrees.
        """
        return float(self._state[0]), float(self._state[1])

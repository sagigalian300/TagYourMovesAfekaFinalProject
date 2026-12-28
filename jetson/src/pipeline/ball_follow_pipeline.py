"""The complete flow: capture, record, detect, track and turn the camera."""

import threading
import time
from typing import Optional

from jetson.src.camera.camera import Camera
from jetson.src.camera.pan_geometry import PanGeometry
from jetson.src.control.pan_controller import PanController
from jetson.src.control.pan_motor import PanMotor
from jetson.src.detection.ball_detector import BallDetector
from jetson.src.pipeline.latest_frame import CapturedFrame, LatestFrame
from jetson.src.recording.detection_log import DetectionLog
from jetson.src.recording.video_recorder import VideoRecorder
from jetson.src.tracking.ball_tracker import BallTracker


class BallFollowPipeline:
    """Connects all the parts and runs them together.

    Capturing runs on the caller's thread, and detection on a second one, so slow detection never
    costs recorded frames. All parts are passed in, so the PC and Jetson versions differ only in
    which camera, motor and model file are given here. An instance can run once.

    Attributes:
        recorded_count (int): Frames that were recorded.
        dropped_count (int): Frames that were lost because the encoder was too slow. Should be 0.
    """

    def __init__(
        self,
        camera: Camera,
        horizontal_fov_deg: float,
        detector: BallDetector,
        tracker: BallTracker,
        controller: PanController,
        motor: PanMotor,
        recorder: VideoRecorder,
        detection_log: DetectionLog,
    ):
        """Initializes the pipeline without starting anything.

        Args:
            camera (Camera): Source of the frames.
            horizontal_fov_deg (float): Horizontal field of view of the camera, in degrees.
            detector (BallDetector): Finds balls in an image.
            tracker (BallTracker): Follows the ball between detections.
            controller (PanController): Decides where the camera should point.
            motor (PanMotor): Turns the camera.
            recorder (VideoRecorder): Records the video.
            detection_log (DetectionLog): Stores the detected ball positions.
        """
        self.recorded_count: int = 0
        self.dropped_count: int = 0
        self._camera: Camera = camera
        self._horizontal_fov_deg: float = horizontal_fov_deg
        self._detector: BallDetector = detector
        self._tracker: BallTracker = tracker
        self._controller: PanController = controller
        self._motor: PanMotor = motor
        self._recorder: VideoRecorder = recorder
        self._detection_log: DetectionLog = detection_log

        self._latest_frame: LatestFrame = LatestFrame()
        self._stop_requested: threading.Event = threading.Event()
        self._detection_error: Optional[Exception] = None

    @property
    def skipped_count(self) -> int:
        """int: Recorded frames that the detector didn't process. Normal when it is slow."""
        return self._latest_frame.skipped_count

    def run(self) -> None:
        """Runs until the camera ends or stop() is called.

        Raises:
            RuntimeError: If a part can't start, or if following the ball failed. In the second
                case the recording continued and was saved.
        """
        detection_thread: Optional[threading.Thread] = None
        try:
            self._camera.open()
            # The frame size is only known once the camera is open
            geometry = PanGeometry(self._camera.frame_size, self._horizontal_fov_deg)
            self._recorder.start(self._camera.fps, self._camera.frame_size)
            self._motor.start()
            detection_thread = threading.Thread(
                target=self._follow_ball, args=(geometry,), name="ball-detection"
            )
            detection_thread.start()
            self._capture_frames()
        finally:
            # Detection ends first, because it still uses the motor and the log
            self._latest_frame.close()
            if detection_thread is not None:
                detection_thread.join()
            # A motor that fails to stop must not prevent the recording from being saved
            try:
                self._motor.stop()
            finally:
                self._camera.close()
                self._recorder.stop()
                self._detection_log.save()

        if self._detection_error is not None:
            raise RuntimeError("Following the ball failed; the recording was saved") from self._detection_error

    def stop(self) -> None:
        """Asks run() to finish after the current frame. Can be called from any thread."""
        self._stop_requested.set()

    def _capture_frames(self) -> None:
        """Passes every camera frame to the recorder and the newest one to the detector."""
        start_time_s: Optional[float] = None
        while not self._stop_requested.is_set():
            captured = self._camera.read()
            if captured is None:
                return
            image, capture_time_s = captured
            # Read right after the capture: by the time detection finishes the camera has already
            # turned, and a newer angle would place the ball in the wrong direction
            camera_pan_deg = self._motor.get_angle_deg()

            # A frame that isn't in the video gets no number and no log entry. Otherwise all the
            # later positions would be matched to the wrong video frames.
            if not self._recorder.submit(image):
                self.dropped_count += 1
                continue

            if start_time_s is None:
                start_time_s = capture_time_s
            frame = CapturedFrame(self.recorded_count, capture_time_s, camera_pan_deg, image)
            self._detection_log.add_frame(frame.frame_number, (capture_time_s - start_time_s) * 1000)
            self._latest_frame.put(frame)
            self.recorded_count += 1

    def _follow_ball(self, geometry: PanGeometry) -> None:
        """Processes the newest frame again and again until no more frames come.

        Args:
            geometry (PanGeometry): Converts pixels to directions.
        """
        try:
            while (frame := self._latest_frame.take()) is not None:
                self._process(frame, geometry)
        except Exception as error:  # pylint: disable=broad-except
            # A game can't be filmed again, so a failure here must not end the recording. The
            # error is kept and raised by run() at the end.
            self._detection_error = error
            self._motor.stop()

    def _process(self, frame: CapturedFrame, geometry: PanGeometry) -> None:
        """Detects the ball in one frame and turns the camera toward it.

        Args:
            frame (CapturedFrame): The frame to process.
            geometry (PanGeometry): Converts pixels to directions.
        """
        balls = self._detector.detect(frame.image)
        directions = [
            geometry.pixel_to_direction(
                (ball.x1 + ball.x2) / 2, (ball.y1 + ball.y2) / 2, frame.camera_pan_deg
            )
            for ball in balls
        ]
        track = self._tracker.update(directions, frame.capture_time_s)
        if track.matched_index is not None:
            self._detection_log.set_ball(frame.frame_number, balls[track.matched_index])

        # The tracker uses the capture time, but the controller uses the current time, because
        # its speed limits apply to the movement that happens now
        target = self._controller.update(track, self._motor.get_angle_deg(), time.monotonic())
        self._motor.move_to(target)

"""YOLO pose inference and image-to-NBA-court homography utilities."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from contract.court.CourtMapping import CourtMapping
from src.court_keypoints import (
    NBA_CORNER_THREE_Y,
    NBA_COURT_LENGTH,
    NBA_COURT_WIDTH,
    NBA_LEFT_HOOP,
    NBA_RIGHT_HOOP,
    NBA_THREE_PT_RADIUS,
    get_active_keypoints,
)

KeypointPrediction = Dict[int, Tuple[float, float, float]]


class CourtMapper:
    """Detects NBA court landmarks and maps image coordinates to court meters."""

    MODEL_FILENAME = "yolo11m_court_v15_db_1280px_best.pt"
    MAX_CARRY_OVER_FRAMES = 15
    MAX_MEAN_REPROJECTION_ERROR_PX = 25.0
    MAX_RANSAC_REPROJECTION_ERROR_METERS = 0.3

    def __init__(
        self,
        model_path: Optional[str] = None,
        imgsz: int = 1280,
        stretch_to_square: bool = True,
        model: Optional[object] = None,
    ):
        """Loads local pose weights and prepares inference state.

        Args:
            model_path (Optional[str], optional): Local weights path. Defaults to
                ``COURT_MODEL_PATH`` or ``weights/yolo11m_court_v15_db_1280px_best.pt``.
            imgsz (int, optional): Square inference size in pixels. Defaults to 1280.
            stretch_to_square (bool, optional): Retained for compatibility.
                Inference always stretches input frames to a square. Defaults to True.
            model (Optional[object], optional): An already-loaded model, useful for
                controlled integrations and tests. Defaults to None.

        Raises:
            ValueError: If ``imgsz`` is not positive.
            FileNotFoundError: If the configured local model file is missing.
        """
        if imgsz <= 0:
            raise ValueError("imgsz must be a positive integer.")
        self.imgsz = imgsz
        self.stretch_to_square = True
        self._homography: Optional[np.ndarray] = None
        self._confidence = 0.0
        self._num_keypoints_used = 0
        self._missed_frames = 0
        self._inference_start_frame: Optional[int] = None

        if model is not None:
            self.model = model
            return

        configured_path = model_path or os.environ.get("COURT_MODEL_PATH")
        if configured_path is None:
            configured_path = str(
                Path(__file__).resolve().parents[1] / "weights" / self.MODEL_FILENAME
            )
        self.model_path = Path(configured_path).expanduser()
        if not self.model_path.is_file():
            raise FileNotFoundError(
                "Court pose weights were not found at "
                f"'{self.model_path}'. Place {self.MODEL_FILENAME} in the weights "
                "directory or set COURT_MODEL_PATH."
            )

        from ultralytics import YOLO

        self.model = YOLO(str(self.model_path))

    @staticmethod
    def _to_numpy(values: object) -> np.ndarray:
        """Converts a model tensor or array to a NumPy array.

        Args:
            values (object): Tensor-like value returned by Ultralytics.

        Returns:
            np.ndarray: CPU NumPy representation.
        """
        if hasattr(values, "cpu"):
            values = values.cpu()
        if hasattr(values, "numpy"):
            values = values.numpy()
        return np.asarray(values)

    @staticmethod
    def _rescale_keypoints(
        points: KeypointPrediction,
        orig_width: int,
        orig_height: int,
        imgsz: int,
    ) -> KeypointPrediction:
        """Rescales square-inference coordinates into the original image frame.

        Args:
            points (KeypointPrediction): Index to ``(x, y, confidence)`` mapping.
            orig_width (int): Original frame width in pixels.
            orig_height (int): Original frame height in pixels.
            imgsz (int): Side length of the square inference frame.

        Returns:
            KeypointPrediction: Coordinates in the original frame's pixel space.
        """
        scale_x = orig_width / float(imgsz)
        scale_y = orig_height / float(imgsz)
        return {
            index: (x * scale_x, y * scale_y, confidence)
            for index, (x, y, confidence) in points.items()
        }

    def detect_keypoints(
        self, cv_frame: np.ndarray, conf_threshold: float = 0.0
    ) -> KeypointPrediction:
        """Runs pose inference and returns the strongest prediction per index.

        When square stretching is enabled, model coordinates are converted back
        to the dimensions of ``cv_frame``.

        Args:
            cv_frame (np.ndarray): Input frame in OpenCV BGR format.
            conf_threshold (float, optional): Minimum confidence to include.
                Defaults to 0.0.

        Returns:
            KeypointPrediction: Detected index to ``(x, y, confidence)`` mapping.

        Raises:
            ValueError: If the input frame is empty or invalid.
        """
        if cv_frame is None or cv_frame.size == 0:
            raise ValueError("cv_frame must be a non-empty image.")
        orig_height, orig_width = cv_frame.shape[:2]
        infer_frame = cv2.resize(cv_frame, (self.imgsz, self.imgsz))
        results = self.model(
            infer_frame,
            imgsz=self.imgsz,
            conf=0.01,
            verbose=False,
        )
        predictions: KeypointPrediction = {}
        if not results:
            return predictions

        keypoints = getattr(results[0], "keypoints", None)
        if keypoints is None or getattr(keypoints, "xy", None) is None:
            return predictions
        coordinates = self._to_numpy(keypoints.xy)
        confidences_value = getattr(keypoints, "conf", None)
        if confidences_value is None:
            return predictions
        confidences = self._to_numpy(confidences_value)
        if coordinates.ndim == 2:
            coordinates = coordinates[np.newaxis, ...]
        if confidences.ndim == 1:
            confidences = confidences[np.newaxis, ...]

        for instance_index in range(min(len(coordinates), len(confidences))):
            for keypoint_index, point in enumerate(coordinates[instance_index]):
                confidence = float(confidences[instance_index][keypoint_index])
                if confidence < conf_threshold:
                    continue
                existing = predictions.get(keypoint_index)
                if existing is None or confidence > existing[2]:
                    predictions[keypoint_index] = (
                        float(point[0]),
                        float(point[1]),
                        confidence,
                    )

        return self._rescale_keypoints(
            predictions, orig_width, orig_height, self.imgsz
        )

    @staticmethod
    def _make_mapping(
        frame_number: int,
        timestamp_ms: float,
        homography: Optional[np.ndarray],
        status: str,
        confidence: float = 0.0,
        num_keypoints_used: int = 0,
    ) -> CourtMapping:
        """Creates a contract instance from the mapper's current state."""
        matrix = homography.tolist() if homography is not None else None
        return CourtMapping(
            frame_number=frame_number,
            timestamp_ms=timestamp_ms,
            court_detected=homography is not None,
            status=status,
            homography_matrix=matrix,
            num_keypoints_used=num_keypoints_used,
            confidence=confidence if homography is not None else 0.0,
        )

    def _carry_or_lose(self, frame_number: int, timestamp_ms: float) -> CourtMapping:
        """Carries the cached mapping through the allowed miss window."""
        self._missed_frames += 1
        if (
            self._homography is not None
            and self._missed_frames <= self.MAX_CARRY_OVER_FRAMES
        ):
            return self._make_mapping(
                frame_number,
                timestamp_ms,
                self._homography,
                "carried_over",
                self._confidence,
                self._num_keypoints_used,
            )

        self._homography = None
        self._confidence = 0.0
        self._num_keypoints_used = 0
        return self._make_mapping(frame_number, timestamp_ms, None, "lost")

    def process_frame(
        self,
        cv_frame: np.ndarray,
        frame_number: int,
        timestamp_ms: float,
        camera_mode: str = "moving",
        conf_threshold: float = 0.5,
        frame_stride: int = 1,
    ) -> CourtMapping:
        """Maps a frame to court coordinates or reuses the most recent mapping.

        Frames are inferred in their native full-court orientation without
        horizontal flipping, preserving the model's distinct left and right
        landmark indices.

        Args:
            cv_frame (np.ndarray): Input frame in OpenCV BGR format.
            frame_number (int): Sequential frame number.
            timestamp_ms (float): Timestamp of the frame in milliseconds.
            camera_mode (str, optional): ``moving`` recomputes the mapping;
                ``static`` locks the first valid mapping. Defaults to ``moving``.
            conf_threshold (float, optional): Minimum keypoint confidence.
                Defaults to 0.5.
            frame_stride (int, optional): Run inference every Nth frame.
                Intermediate frames reuse the cache. Defaults to 1.

        Returns:
            CourtMapping: The fresh, carried-over, or lost mapping for this frame.

        Raises:
            ValueError: If camera mode or frame stride is invalid.
        """
        if camera_mode not in ("moving", "static"):
            raise ValueError("camera_mode must be 'moving' or 'static'.")
        if frame_stride < 1:
            raise ValueError("frame_stride must be at least 1.")
        if cv_frame is not None and cv_frame.ndim == 3 and cv_frame.shape[2] == 4:
            cv_frame = cv2.cvtColor(cv_frame, cv2.COLOR_BGRA2BGR)

        if camera_mode == "static" and self._homography is not None:
            return self._make_mapping(
                frame_number,
                timestamp_ms,
                self._homography,
                "carried_over",
                self._confidence,
                self._num_keypoints_used,
            )
        if self._inference_start_frame is None:
            self._inference_start_frame = frame_number
        if (frame_number - self._inference_start_frame) % frame_stride != 0:
            return self._carry_or_lose(frame_number, timestamp_ms)

        active_keypoints = get_active_keypoints()
        detected = self.detect_keypoints(cv_frame, conf_threshold)
        source_points: List[Tuple[float, float]] = []
        target_points: List[Tuple[float, float]] = []
        point_confidences: List[float] = []
        for index, court_coordinates in active_keypoints.items():
            prediction = detected.get(index)
            if prediction is None or prediction[2] < conf_threshold:
                continue
            source_points.append((prediction[0], prediction[1]))
            target_points.append(court_coordinates)
            point_confidences.append(prediction[2])

        if len(source_points) < 4:
            return self._carry_or_lose(frame_number, timestamp_ms)

        source_array = np.asarray(source_points, dtype=np.float32)
        target_array = np.asarray(target_points, dtype=np.float32)
        homography, inlier_mask = cv2.findHomography(
            source_array,
            target_array,
            cv2.RANSAC,
            self.MAX_RANSAC_REPROJECTION_ERROR_METERS,
        )
        if homography is None or inlier_mask is None or not np.isfinite(homography).all():
            return self._carry_or_lose(frame_number, timestamp_ms)

        inliers = inlier_mask.ravel().astype(bool)
        used_count = int(np.count_nonzero(inliers))
        if used_count < 4:
            return self._carry_or_lose(frame_number, timestamp_ms)

        try:
            inverse_homography = np.linalg.inv(homography)
        except np.linalg.LinAlgError:
            return self._carry_or_lose(frame_number, timestamp_ms)
        if not np.isfinite(inverse_homography).all():
            return self._carry_or_lose(frame_number, timestamp_ms)

        projected_image_points = cv2.perspectiveTransform(
            target_array[inliers].reshape(-1, 1, 2),
            inverse_homography,
        ).reshape(-1, 2)
        reprojection_errors = np.linalg.norm(
            projected_image_points - source_array[inliers],
            axis=1,
        )
        mean_reprojection_error = float(np.mean(reprojection_errors))
        if (
            not np.isfinite(mean_reprojection_error)
            or mean_reprojection_error > self.MAX_MEAN_REPROJECTION_ERROR_PX
        ):
            return self._carry_or_lose(frame_number, timestamp_ms)

        used_confidences = np.asarray(point_confidences)[inliers]
        self._homography = homography
        self._confidence = float(np.mean(used_confidences))
        self._num_keypoints_used = used_count
        self._missed_frames = 0
        return self._make_mapping(
            frame_number,
            timestamp_ms,
            self._homography,
            "fresh",
            self._confidence,
            self._num_keypoints_used,
        )

    @staticmethod
    def pixel_to_court_coords(
        x: float,
        y: float,
        homography_matrix: Optional[List[List[float]]],
    ) -> Optional[Tuple[float, float]]:
        """Projects one image pixel coordinate into NBA court meters.

        Args:
            x (float): Image x-coordinate in pixels.
            y (float): Image y-coordinate in pixels.
            homography_matrix (Optional[List[List[float]]]): Image-to-court matrix.

        Returns:
            Optional[Tuple[float, float]]: Court ``(x, y)`` in meters, or None
                when no homography is available.
        """
        if homography_matrix is None:
            return None
        point = np.asarray([[[x, y]]], dtype=np.float32)
        matrix = np.asarray(homography_matrix, dtype=np.float64)
        projected = cv2.perspectiveTransform(point, matrix)[0][0]
        return float(projected[0]), float(projected[1])

    @staticmethod
    def court_to_pixel(
        court_xy: Tuple[float, float],
        homography_matrix: Optional[List[List[float]]],
    ) -> Optional[Tuple[float, float]]:
        """Projects one NBA court coordinate into image pixels.

        Args:
            court_xy (Tuple[float, float]): Court coordinate in meters.
            homography_matrix (Optional[List[List[float]]]): Image-to-court matrix.

        Returns:
            Optional[Tuple[float, float]]: Image ``(x, y)`` in pixels, or None
                when the homography is missing, invalid, or singular.
        """
        if homography_matrix is None:
            return None
        matrix = np.asarray(homography_matrix, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            return None
        try:
            inverse_homography = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            return None

        projected = inverse_homography @ np.asarray(
            (court_xy[0], court_xy[1], 1.0),
            dtype=np.float64,
        )
        if (
            not np.isfinite(projected).all()
            or abs(float(projected[2])) <= np.finfo(np.float64).eps
        ):
            return None
        return (
            float(projected[0] / projected[2]),
            float(projected[1] / projected[2]),
        )

    @staticmethod
    def get_player_zone(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        homography_matrix: Optional[List[List[float]]],
    ) -> str:
        """Classifies a player's foot point as 2pt, 3pt, or out of bounds.

        The bounding-box foot point is its bottom-center. Three-point corners
        are recognized using the corner line and the arc uses hoop distance.

        Args:
            x1 (float): Bounding box top-left x-coordinate.
            y1 (float): Bounding box top-left y-coordinate.
            x2 (float): Bounding box bottom-right x-coordinate.
            y2 (float): Bounding box bottom-right y-coordinate.
            homography_matrix (Optional[List[List[float]]]): Image-to-court matrix.

        Returns:
            str: One of ``unknown``, ``out_of_bounds``, ``3pt``, or ``2pt``.
        """
        court_point = CourtMapper.pixel_to_court_coords(
            (x1 + x2) / 2.0, y2, homography_matrix
        )
        if court_point is None:
            return "unknown"
        court_x, court_y = court_point
        if not (
            0.0 <= court_x <= NBA_COURT_LENGTH
            and 0.0 <= court_y <= NBA_COURT_WIDTH
        ):
            return "out_of_bounds"

        in_top_corner = court_y <= NBA_CORNER_THREE_Y
        in_bottom_corner = court_y >= NBA_COURT_WIDTH - NBA_CORNER_THREE_Y
        if (
            (court_x <= 4.27 or court_x >= 24.38)
            and (in_top_corner or in_bottom_corner)
        ):
            return "3pt"

        hoop = NBA_LEFT_HOOP if court_x <= NBA_COURT_LENGTH / 2.0 else NBA_RIGHT_HOOP
        distance = float(np.hypot(court_x - hoop[0], court_y - hoop[1]))
        return "3pt" if distance >= NBA_THREE_PT_RADIUS else "2pt"

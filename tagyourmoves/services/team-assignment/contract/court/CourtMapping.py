"""Contract model for image-to-court homography results."""

from typing import List, Optional


class CourtMapping:
    """Represents the detected mapping from image pixels to NBA court coordinates.

    Attributes:
        frame_number (int): The sequential index of the frame in the video.
        timestamp_ms (float): Time in milliseconds from the start of the video.
        court_detected (bool): Whether a usable court mapping is available.
        status (str): Mapping state: ``fresh``, ``carried_over``, or ``lost``.
        homography_matrix (Optional[List[List[float]]]): Image-to-court 3x3 matrix.
        num_keypoints_used (int): Number of keypoints used by the mapping.
        confidence (float): Mean confidence of the keypoints used, from 0 to 1.
        court_standard (str): Court standard represented by the mapping.
    """

    def __init__(
        self,
        frame_number: int,
        timestamp_ms: float,
        court_detected: bool,
        status: str = "lost",
        homography_matrix: Optional[List[List[float]]] = None,
        num_keypoints_used: int = 0,
        confidence: float = 0.0,
        court_standard: str = "NBA",
    ):
        """Initializes a court mapping for one video frame.

        Args:
            frame_number (int): The sequential index of the frame in the video.
            timestamp_ms (float): Time in milliseconds from the start of the video.
            court_detected (bool): Whether a usable court mapping is available.
            status (str, optional): Mapping state. Defaults to ``lost``.
            homography_matrix (Optional[List[List[float]]], optional): The 3x3
                image-pixel-to-court-meter transform. Defaults to None.
            num_keypoints_used (int, optional): Number of keypoints used.
                Defaults to 0.
            confidence (float, optional): Mean confidence of the keypoints used.
                Defaults to 0.0.
            court_standard (str, optional): Court dimensions standard.
                Defaults to ``NBA``.
        """
        self.frame_number: int = frame_number
        self.timestamp_ms: float = timestamp_ms
        self.court_detected: bool = court_detected
        self.status: str = status
        self.homography_matrix: Optional[List[List[float]]] = homography_matrix
        self.num_keypoints_used: int = num_keypoints_used
        self.confidence: float = confidence
        self.court_standard: str = court_standard

    def to_dict(self) -> dict:
        """Returns the mapping as a JSON-serializable dictionary.

        Returns:
            dict: A dictionary containing all contract fields.
        """
        return {
            "frame_number": self.frame_number,
            "timestamp_ms": self.timestamp_ms,
            "court_detected": self.court_detected,
            "status": self.status,
            "homography_matrix": self.homography_matrix,
            "num_keypoints_used": self.num_keypoints_used,
            "confidence": self.confidence,
            "court_standard": self.court_standard,
        }

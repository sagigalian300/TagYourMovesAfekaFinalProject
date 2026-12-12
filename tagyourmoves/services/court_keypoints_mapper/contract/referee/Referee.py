from typing import List, Optional


class Referee:
    """
    Represents a detected referee in a frame.

    Attributes:
        confidence (float): The confidence score of the detection.
        x1 (float): The x-coordinate of the TOP-LEFT corner of the bounding box.
        y1 (float): The y-coordinate of the TOP-LEFT corner of the bounding box.
        x2 (float): The x-coordinate of the BOTTOM-RIGHT corner of the bounding box.
        y2 (float): The y-coordinate of the BOTTOM-RIGHT corner of the bounding box.
        tracking_id (Optional[int]): The ID assigned by the tracking algorithm.
        shirt_number (Optional[int]): The identified shirt number of the referee.
        signature (Optional[List[float]]): Feature vector (embedding) representing the referee's appearance for tracking.
        has_ball (bool): Indicates whether the referee is currently holding the ball.
    """

    def __init__(
        self,
        confidence: float,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        tracking_id: Optional[int] = None,
        shirt_number: Optional[int] = None,
        signature: Optional[List[float]] = None,
    ):
        """
        Initializes the Referee instance.

        Args:
            confidence (float): The model's confidence score for this detection.
            x1 (float): TOP-LEFT x-coordinate of the bounding box.
            y1 (float): TOP-LEFT y-coordinate of the bounding box.
            x2 (float): BOTTOM-RIGHT x-coordinate of the bounding box.
            y2 (float): BOTTOM-RIGHT y-coordinate of the bounding box.
            tracking_id (Optional[int], optional): ID assigned by the tracking algorithm. Defaults to None.
            shirt_number (Optional[int], optional): Identified shirt number if detected. Defaults to None.
            signature (Optional[List[float]], optional): Appearance embedding vector for tracking. Defaults to None.
        """
        self.confidence: float = confidence
        self.x1: float = x1
        self.y1: float = y1
        self.x2: float = x2
        self.y2: float = y2

        self.tracking_id: Optional[int] = tracking_id
        self.shirt_number: Optional[int] = shirt_number
        self.signature: Optional[List[float]] = signature

        # Initialized with False by default
        self.has_ball: bool = False
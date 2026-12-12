"""NBA court dimensions and 24 verified landmarks for the 33-keypoint model."""

from enum import IntEnum
from typing import Dict, Tuple

NBA_COURT_LENGTH = 28.65
NBA_COURT_WIDTH = 15.24
NBA_LEFT_HOOP = (1.575, 7.62)
NBA_RIGHT_HOOP = (27.075, 7.62)
NBA_LEFT_3PT_ARC_APEX = (8.814, 7.62)
NBA_RIGHT_3PT_ARC_APEX = (19.836, 7.62)
NBA_THREE_PT_RADIUS = 7.24
NBA_CORNER_THREE_Y = 0.914


class CourtKeypoint(IntEnum):
    """Maps 24 verified YOLO11m-pose indices (0..32) to NBA court landmarks.

    Only exact, visually verified geometric intersections are included.
    Unverified or ambiguous model indices are intentionally omitted.
    """

    # --- Left Half and Half Court ---
    TOP_LEFT_CORNER = 0
    LEFT_CORNER_3_TOP = 1
    LEFT_PAINT_TOP_BASELINE = 2
    LEFT_PAINT_BOTTOM_BASELINE = 3
    LEFT_CORNER_3_BOTTOM = 4
    LEFT_HOOP_CENTER = 6
    LEFT_3PT_BREAK_TOP = 7
    LEFT_3PT_BREAK_BOTTOM = 8
    LEFT_FREE_THROW_TOP = 9
    LEFT_FREE_THROW_CENTER = 10
    LEFT_FREE_THROW_BOTTOM = 11
    HALF_COURT_TOP_SIDELINE = 12

    # --- Right Half and Half Court ---
    HALF_COURT_TOP_SIDELINE_RIGHT = 18
    RIGHT_3PT_ARC_APEX = 19
    RIGHT_FREE_THROW_TOP = 21
    RIGHT_FREE_THROW_CENTER = 22
    RIGHT_FREE_THROW_BOTTOM = 23
    RIGHT_3PT_BREAK_TOP = 24
    RIGHT_3PT_BREAK_BOTTOM = 25
    RIGHT_HOOP_CENTER = 26
    TOP_RIGHT_CORNER = 27
    RIGHT_CORNER_3_TOP = 28
    RIGHT_PAINT_TOP_BASELINE = 29
    RIGHT_PAINT_BOTTOM_BASELINE = 30


NBA_KEYPOINTS_METERS: Dict[CourtKeypoint, Tuple[float, float]] = {
    # Left Half and Half Court
    CourtKeypoint.TOP_LEFT_CORNER: (0.0, 0.0),
    CourtKeypoint.LEFT_CORNER_3_TOP: (0.0, 0.914),
    CourtKeypoint.LEFT_PAINT_TOP_BASELINE: (0.0, 5.18),
    CourtKeypoint.LEFT_PAINT_BOTTOM_BASELINE: (0.0, 10.06),
    CourtKeypoint.LEFT_CORNER_3_BOTTOM: (0.0, 14.326),
    CourtKeypoint.LEFT_HOOP_CENTER: (1.575, 7.62),
    CourtKeypoint.LEFT_3PT_BREAK_TOP: (4.27, 0.914),
    CourtKeypoint.LEFT_3PT_BREAK_BOTTOM: (4.27, 14.326),
    CourtKeypoint.LEFT_FREE_THROW_TOP: (5.79, 5.18),
    CourtKeypoint.LEFT_FREE_THROW_CENTER: (5.79, 7.62),
    CourtKeypoint.LEFT_FREE_THROW_BOTTOM: (5.79, 10.06),
    CourtKeypoint.HALF_COURT_TOP_SIDELINE: (14.325, 0.0),

    # Right Half and Half Court
    CourtKeypoint.HALF_COURT_TOP_SIDELINE_RIGHT: (14.325, 0.0),
    CourtKeypoint.RIGHT_3PT_ARC_APEX: (19.836, 7.62),
    CourtKeypoint.RIGHT_FREE_THROW_TOP: (22.86, 5.18),
    CourtKeypoint.RIGHT_FREE_THROW_CENTER: (22.86, 7.62),
    CourtKeypoint.RIGHT_FREE_THROW_BOTTOM: (22.86, 10.06),
    CourtKeypoint.RIGHT_3PT_BREAK_TOP: (24.38, 0.914),
    CourtKeypoint.RIGHT_3PT_BREAK_BOTTOM: (24.38, 14.326),
    CourtKeypoint.RIGHT_HOOP_CENTER: (27.075, 7.62),
    CourtKeypoint.TOP_RIGHT_CORNER: (28.65, 0.0),
    CourtKeypoint.RIGHT_CORNER_3_TOP: (28.65, 0.914),
    CourtKeypoint.RIGHT_PAINT_TOP_BASELINE: (28.65, 5.18),
    CourtKeypoint.RIGHT_PAINT_BOTTOM_BASELINE: (28.65, 10.06),
}


def get_active_keypoints() -> Dict[int, Tuple[float, float]]:
    """Returns court coordinates for the 24 verified model keypoint indices.

    Returns:
        Dict[int, Tuple[float, float]]: Model index to NBA court coordinate.
    """
    return {
        int(keypoint.value): coordinates
        for keypoint, coordinates in NBA_KEYPOINTS_METERS.items()
    }


def get_active_keypoint_map() -> Dict[int, Tuple[float, float]]:
    """Returns the verified model index-to-court-coordinate mapping.

    Returns:
        Dict[int, Tuple[float, float]]: Model index to NBA court coordinate.
    """
    return get_active_keypoints()

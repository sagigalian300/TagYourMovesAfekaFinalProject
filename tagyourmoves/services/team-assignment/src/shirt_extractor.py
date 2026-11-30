"""
Module for isolating clean shirt pixels from a player crop using the custom YOLO binary mask.
"""

import cv2
import numpy as np


def extract_shirt_from_player(
    player_crop: np.ndarray,
    segmentation_mask: np.ndarray
) -> np.ndarray:
    """Extracts isolated shirt pixels from a player crop using a binary segmentation mask.

    Args:
        player_crop (np.ndarray): Cropped BGR image of the player.
        segmentation_mask (np.ndarray): 2D uint8 binary mask (0 or 255) matching player_crop.

    Returns:
        np.ndarray: Masked BGR image containing only the clean jersey pixels
            (background set to [0, 0, 0]).
    """
    if player_crop.size == 0 or segmentation_mask.size == 0:
        return np.zeros_like(player_crop)

    # Apply binary mask directly onto player crop
    return cv2.bitwise_and(player_crop, player_crop, mask=segmentation_mask)
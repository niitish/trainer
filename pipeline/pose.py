"""mediapipe pose landmarks per frame."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

LANDMARK_COUNT = 33


@dataclass(frozen=True)
class PoseTrack:
    """landmarks for every sampled frame of one video.

    points are normalized image coordinates (x right, y down, both 0..1).
    """

    fps: float
    width_px: int
    height_px: int
    timestamps_s: NDArray[np.float64]  # shape (n,)
    points: NDArray[np.float64]  # shape (n, 33, 2)
    visibility: NDArray[np.float64]  # shape (n, 33), 0..1

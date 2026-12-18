"""pixel-to-centimeter calibration and speed estimation."""

import numpy as np
from numpy.typing import NDArray

from pipeline.pose import PoseTrack
from pipeline.smooth import to_pixels

NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

# approximate standing landmark distances as fractions of total body height
NOSE_ANKLE_HEIGHT_RATIO = 0.93
SHOULDER_HIP_HEIGHT_RATIO = 0.29
HIP_KNEE_HEIGHT_RATIO = 0.245
KNEE_ANKLE_HEIGHT_RATIO = 0.246


def estimate_px_per_cm(track: PoseTrack, height_cm: float = 170.0) -> float:
    """estimate pixels per centimeter from median standing body proportions.

    uses nose-to-ankle length when available and falls back to torso and leg segment
    lengths when the nose or ankles are missing across all frames. landmarks set to NaN
    are ignored, and the result is the median of the usable per-frame estimates.
    """
    if height_cm <= 0:
        raise ValueError("height_cm must be positive")
    points_px = to_pixels(track)
    nose = points_px[:, NOSE]
    shoulders = _nan_safe_midpoint(points_px[:, LEFT_SHOULDER], points_px[:, RIGHT_SHOULDER])
    hips = _nan_safe_midpoint(points_px[:, LEFT_HIP], points_px[:, RIGHT_HIP])
    knees = _nan_safe_midpoint(points_px[:, LEFT_KNEE], points_px[:, RIGHT_KNEE])
    ankles = _nan_safe_midpoint(points_px[:, LEFT_ANKLE], points_px[:, RIGHT_ANKLE])

    scale = _median_scale(_distance_px(nose, ankles) / (NOSE_ANKLE_HEIGHT_RATIO * height_cm))
    if not np.isfinite(scale):
        segment_estimates = np.concatenate(
            [
                _distance_px(shoulders, hips) / (SHOULDER_HIP_HEIGHT_RATIO * height_cm),
                _distance_px(hips, knees) / (HIP_KNEE_HEIGHT_RATIO * height_cm),
                _distance_px(knees, ankles) / (KNEE_ANKLE_HEIGHT_RATIO * height_cm),
            ]
        )
        scale = _median_scale(segment_estimates)
    if not np.isfinite(scale):
        raise ValueError("no usable frames to estimate pixels per centimeter")
    return scale


def speed_mps(
    positions_px: NDArray[np.float64],
    timestamps_s: NDArray[np.float64],
    px_per_cm: float,
) -> NDArray[np.float64]:
    """finite-difference speed in meters per second for positions shape (n, 2)."""
    if px_per_cm <= 0:
        raise ValueError("px_per_cm must be positive")
    positions = np.asarray(positions_px, dtype=np.float64)
    timestamps = np.asarray(timestamps_s, dtype=np.float64)
    if positions.ndim == 1:
        positions = positions[:, np.newaxis]
    if positions.ndim != 2 or positions.shape[1] == 0:
        raise ValueError("positions_px must have shape (n, 2) or (n,)")
    frame_count = positions.shape[0]
    if timestamps.shape != (frame_count,):
        raise ValueError("timestamps_s must have shape (n,)")
    if frame_count < 2:
        raise ValueError("at least two frames are required to compute speed")
    if not np.any(np.isfinite(positions)):
        raise ValueError("no usable frames to compute speed")
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("timestamps_s must be finite")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps_s must be strictly increasing")

    velocity_px_s = np.full_like(positions, np.nan, dtype=np.float64)
    velocity_px_s[1:-1] = (positions[2:] - positions[:-2]) / (timestamps[2:] - timestamps[:-2])[
        :, np.newaxis
    ]
    velocity_px_s[0] = (positions[1] - positions[0]) / (timestamps[1] - timestamps[0])
    velocity_px_s[-1] = (positions[-1] - positions[-2]) / (timestamps[-1] - timestamps[-2])
    speed_px_s = np.linalg.norm(velocity_px_s, axis=1)
    valid_position = np.all(np.isfinite(positions), axis=1)
    px_per_m = px_per_cm * 100.0
    result: NDArray[np.float64] = np.where(valid_position, speed_px_s / px_per_m, np.nan)
    return result


def _nan_safe_midpoint(
    left: NDArray[np.float64], right: NDArray[np.float64]
) -> NDArray[np.float64]:
    """average two sides, using whichever side is finite when the other is NaN."""
    stack = np.stack([left, right], axis=0)
    finite = np.isfinite(stack)
    count = np.sum(finite, axis=0)
    total = np.sum(np.where(finite, stack, 0.0), axis=0)
    midpoint = np.full(total.shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=midpoint, where=count > 0)
    return midpoint


def _distance_px(start: NDArray[np.float64], end: NDArray[np.float64]) -> NDArray[np.float64]:
    """per-frame euclidean distance with NaN where either endpoint is missing."""
    difference = end - start
    distance: NDArray[np.float64] = np.hypot(difference[..., 0], difference[..., 1])
    return distance


def _median_scale(candidates: NDArray[np.float64]) -> float:
    """median of positive finite candidates, or NaN when none are usable."""
    usable = candidates[np.isfinite(candidates) & (candidates > 0)]
    if usable.size == 0:
        return float("nan")
    return float(np.median(usable))

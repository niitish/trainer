"""landmark smoothing, visibility filtering and joint angles."""

import itertools

import numpy as np
from numpy.typing import NDArray

from pipeline.pose import PoseTrack

MAX_INTERPOLATION_GAP_S = 0.5


def to_pixels(track: PoseTrack) -> NDArray[np.float64]:
    """convert normalized landmark coordinates to pixel coordinates shape (n, 33, 2)."""
    scale = np.array([track.width_px, track.height_px], dtype=np.float64)
    points_px: NDArray[np.float64] = track.points * scale
    return points_px


def smooth_track(track: PoseTrack, min_visibility: float = 0.5, window: int = 5) -> PoseTrack:
    """filter low-visibility landmarks, interpolate short gaps and smooth the result."""
    if window < 1:
        raise ValueError("window must be at least 1")
    points = np.array(track.points, dtype=np.float64, copy=True)
    points[track.visibility < min_visibility] = np.nan
    interpolated = _interpolate_short_gaps(points, track.timestamps_s)
    smoothed = _nan_moving_average(interpolated, window)
    # frames that were not interpolated stay missing instead of being smeared across long gaps
    smoothed[np.isnan(interpolated)] = np.nan
    return PoseTrack(
        fps=track.fps,
        width_px=track.width_px,
        height_px=track.height_px,
        timestamps_s=track.timestamps_s.copy(),
        points=smoothed,
        visibility=track.visibility.copy(),
    )


def joint_angle_deg(
    a: NDArray[np.float64], b: NDArray[np.float64], c: NDArray[np.float64]
) -> NDArray[np.float64]:
    """angle at b in degrees for pixel-space points a, b, c of shape (n, 2)."""
    point_a = np.asarray(a, dtype=np.float64)
    point_b = np.asarray(b, dtype=np.float64)
    point_c = np.asarray(c, dtype=np.float64)
    vector_ba = point_a - point_b
    vector_bc = point_c - point_b
    dot = np.sum(vector_ba * vector_bc, axis=-1)
    cross = vector_ba[..., 0] * vector_bc[..., 1] - vector_ba[..., 1] * vector_bc[..., 0]
    angle = np.degrees(np.arctan2(np.abs(cross), dot))
    zero_length = (np.linalg.norm(vector_ba, axis=-1) == 0) | (
        np.linalg.norm(vector_bc, axis=-1) == 0
    )
    result: NDArray[np.float64] = np.where(zero_length | ~np.isfinite(angle), np.nan, angle)
    return result


def _interpolate_short_gaps(
    points: NDArray[np.float64], timestamps_s: NDArray[np.float64]
) -> NDArray[np.float64]:
    """linearly interpolate NaN runs whose surrounding samples are at most 0.5 s apart."""
    times = np.asarray(timestamps_s, dtype=np.float64)
    flat: NDArray[np.float64] = points.copy().reshape(points.shape[0], -1)
    for column in range(flat.shape[1]):
        series = flat[:, column]
        valid = np.flatnonzero(np.isfinite(series))
        if valid.size < 2:
            continue
        for left, right in itertools.pairwise(valid):
            if right - left <= 1:
                continue
            span = float(times[right] - times[left])
            if span <= 0 or span > MAX_INTERPOLATION_GAP_S:
                continue
            start = float(series[left])
            end = float(series[right])
            fraction = (times[left + 1 : right] - times[left]) / span
            series[left + 1 : right] = start + fraction * (end - start)
    return flat.reshape(points.shape)


def _nan_moving_average(values: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """centered running mean over time that ignores NaN samples."""
    if window <= 1:
        return np.array(values, dtype=np.float64, copy=True)
    half = window // 2
    left = half
    right = window - 1 - half
    pad_width = ((left, right),) + ((0, 0),) * (values.ndim - 1)
    padded = np.pad(values, pad_width, constant_values=np.nan)
    frame_count = values.shape[0]
    totals = np.zeros_like(values, dtype=np.float64)
    counts = np.zeros_like(values, dtype=np.float64)
    for offset in range(window):
        chunk = padded[offset : offset + frame_count]
        finite = np.isfinite(chunk)
        totals += np.where(finite, chunk, 0.0)
        counts += finite
    result = np.full_like(values, np.nan, dtype=np.float64)
    np.divide(totals, counts, out=result, where=counts > 0)
    return result

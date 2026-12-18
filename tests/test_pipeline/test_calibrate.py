import numpy as np
import pytest
from numpy.typing import NDArray

from pipeline.calibrate import (
    HIP_KNEE_HEIGHT_RATIO,
    KNEE_ANKLE_HEIGHT_RATIO,
    NOSE_ANKLE_HEIGHT_RATIO,
    SHOULDER_HIP_HEIGHT_RATIO,
    estimate_px_per_cm,
    speed_mps,
)
from pipeline.pose import LANDMARK_COUNT, PoseTrack


def _standing_track(
    px_per_cm: float,
    height_cm: float = 170.0,
    frame_count: int = 10,
    *,
    width_px: int = 640,
    height_px: int = 480,
) -> PoseTrack:
    height_px_total = height_cm * px_per_cm
    center_x = width_px / 2.0
    ankle_y = 400.0
    knee_y = ankle_y - KNEE_ANKLE_HEIGHT_RATIO * height_px_total
    hip_y = knee_y - HIP_KNEE_HEIGHT_RATIO * height_px_total
    shoulder_y = hip_y - SHOULDER_HIP_HEIGHT_RATIO * height_px_total
    nose_y = ankle_y - NOSE_ANKLE_HEIGHT_RATIO * height_px_total

    skeleton_px = np.full((LANDMARK_COUNT, 2), np.nan, dtype=np.float64)
    skeleton_px[0] = [center_x, nose_y]
    skeleton_px[11] = [center_x - 20.0, shoulder_y]
    skeleton_px[12] = [center_x + 20.0, shoulder_y]
    skeleton_px[23] = [center_x - 15.0, hip_y]
    skeleton_px[24] = [center_x + 15.0, hip_y]
    skeleton_px[25] = [center_x - 10.0, knee_y]
    skeleton_px[26] = [center_x + 10.0, knee_y]
    skeleton_px[27] = [center_x - 8.0, ankle_y]
    skeleton_px[28] = [center_x + 8.0, ankle_y]
    scale = np.array([width_px, height_px], dtype=np.float64)
    normalized = skeleton_px / scale
    points = np.broadcast_to(normalized, (frame_count, LANDMARK_COUNT, 2)).copy()
    visibility = np.ones((frame_count, LANDMARK_COUNT), dtype=np.float64)
    timestamps = np.arange(frame_count, dtype=np.float64) / 30.0
    return PoseTrack(
        fps=30.0,
        width_px=width_px,
        height_px=height_px,
        timestamps_s=timestamps,
        points=points,
        visibility=visibility,
    )


def test_estimate_px_per_cm_recovers_known_scale() -> None:
    track = _standing_track(px_per_cm=2.0, height_cm=170.0)

    result = estimate_px_per_cm(track, height_cm=170.0)

    assert result == pytest.approx(2.0)


def test_estimate_px_per_cm_ignores_nan_frames_and_one_sided_landmarks() -> None:
    track = _standing_track(px_per_cm=1.5, height_cm=180.0)
    track.points[0:2] = np.nan
    track.points[:, 28, :] = np.nan

    result = estimate_px_per_cm(track, height_cm=180.0)

    assert result == pytest.approx(1.5, rel=0.01)


def test_estimate_px_per_cm_falls_back_to_segments_without_nose() -> None:
    track = _standing_track(px_per_cm=1.25, height_cm=175.0)
    track.points[:, 0, :] = np.nan

    result = estimate_px_per_cm(track, height_cm=175.0)

    assert result == pytest.approx(1.25)


def test_estimate_px_per_cm_raises_when_no_usable_frames() -> None:
    track = _standing_track(px_per_cm=2.0)
    track.points[:] = np.nan

    with pytest.raises(ValueError, match="no usable frames"):
        estimate_px_per_cm(track)


def test_estimate_px_per_cm_rejects_non_positive_height() -> None:
    track = _standing_track(px_per_cm=2.0)

    with pytest.raises(ValueError, match="height_cm"):
        estimate_px_per_cm(track, height_cm=0.0)


def test_speed_mps_computes_constant_velocity() -> None:
    timestamps = np.arange(5, dtype=np.float64) * 0.5
    positions = np.stack([100.0 * timestamps, np.zeros_like(timestamps)], axis=1)

    speed = speed_mps(positions, timestamps, px_per_cm=2.0)

    assert speed.shape == (5,)
    np.testing.assert_allclose(speed, np.full(5, 0.5))


def test_speed_mps_uses_euclidean_norm_of_velocity() -> None:
    timestamps = np.arange(4, dtype=np.float64) * 0.5
    positions = np.stack([3.0 * timestamps, 4.0 * timestamps], axis=1)

    speed = speed_mps(positions, timestamps, px_per_cm=1.0)

    np.testing.assert_allclose(speed, np.full(4, 0.05))


def test_speed_mps_returns_nan_for_missing_positions() -> None:
    timestamps = np.arange(4, dtype=np.float64) * 0.5
    positions = np.stack([100.0 * timestamps, np.zeros_like(timestamps)], axis=1)
    positions[1] = np.nan

    speed = speed_mps(positions, timestamps, px_per_cm=2.0)

    assert np.isnan(speed[0])
    assert np.isnan(speed[1])
    assert speed[3] == pytest.approx(0.5)


def test_speed_mps_raises_when_no_usable_frames() -> None:
    timestamps = np.arange(4, dtype=np.float64) * 0.5
    positions = np.full((4, 2), np.nan, dtype=np.float64)

    with pytest.raises(ValueError, match="no usable frames"):
        speed_mps(positions, timestamps, px_per_cm=2.0)


def test_speed_mps_requires_at_least_two_frames() -> None:
    positions = np.array([[1.0, 2.0]])
    timestamps = np.array([0.0])

    with pytest.raises(ValueError, match="two frames"):
        speed_mps(positions, timestamps, px_per_cm=2.0)


def test_speed_mps_rejects_mismatched_timestamps() -> None:
    positions = np.zeros((3, 2), dtype=np.float64)
    timestamps = np.array([0.0, 1.0], dtype=np.float64)

    with pytest.raises(ValueError, match="timestamps_s"):
        speed_mps(positions, timestamps, px_per_cm=2.0)


def test_speed_mps_rejects_non_increasing_timestamps() -> None:
    positions = np.zeros((3, 2), dtype=np.float64)
    timestamps = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    with pytest.raises(ValueError, match="strictly increasing"):
        speed_mps(positions, timestamps, px_per_cm=2.0)


def test_speed_mps_rejects_non_positive_scale() -> None:
    positions = np.zeros((3, 2), dtype=np.float64)
    timestamps = np.array([0.0, 1.0, 2.0], dtype=np.float64)

    with pytest.raises(ValueError, match="px_per_cm"):
        speed_mps(positions, timestamps, px_per_cm=0.0)


def test_speed_mps_accepts_one_dimensional_positions() -> None:
    timestamps = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    positions: NDArray[np.float64] = np.array([0.0, 100.0, 200.0])

    speed = speed_mps(positions, timestamps, px_per_cm=2.0)

    np.testing.assert_allclose(speed, np.full(3, 0.5))

import numpy as np
import pytest
from numpy.typing import NDArray

from pipeline.pose import LANDMARK_COUNT, PoseTrack
from pipeline.smooth import joint_angle_deg, smooth_track, to_pixels


def _make_track(
    points: NDArray[np.float64],
    visibility: NDArray[np.float64] | None = None,
    timestamps_s: NDArray[np.float64] | None = None,
    *,
    width_px: int = 640,
    height_px: int = 480,
    fps: float = 30.0,
) -> PoseTrack:
    frame_count = points.shape[0]
    if visibility is None:
        visibility = np.ones((frame_count, LANDMARK_COUNT), dtype=np.float64)
    if timestamps_s is None:
        timestamps_s = np.arange(frame_count, dtype=np.float64) / fps
    return PoseTrack(
        fps=fps,
        width_px=width_px,
        height_px=height_px,
        timestamps_s=timestamps_s,
        points=points,
        visibility=visibility,
    )


def test_smooth_track_sets_low_visibility_points_to_nan() -> None:
    frame_count = 8
    points = np.full((frame_count, LANDMARK_COUNT, 2), 0.5, dtype=np.float64)
    visibility = np.ones((frame_count, LANDMARK_COUNT), dtype=np.float64)
    visibility[:, 3] = 0.4
    track = _make_track(points, visibility)

    result = smooth_track(track, min_visibility=0.5, window=5)

    assert np.isnan(result.points[:, 3]).all()
    assert np.isfinite(result.points[:, 0]).all()


def test_smooth_track_interpolates_short_gap_linearly() -> None:
    frame_count = 8
    timestamps = np.arange(frame_count, dtype=np.float64) / 30.0
    points = np.zeros((frame_count, LANDMARK_COUNT, 2), dtype=np.float64)
    expected_x = np.linspace(0.0, 0.7, frame_count)
    points[:, 5, 0] = expected_x
    points[:, 5, 1] = 0.2
    visibility = np.ones((frame_count, LANDMARK_COUNT), dtype=np.float64)
    visibility[3:5, 5] = 0.1
    track = _make_track(points, visibility, timestamps)

    result = smooth_track(track, min_visibility=0.5, window=1)

    np.testing.assert_allclose(result.points[:, 5, 0], expected_x)


def test_smooth_track_leaves_long_gap_nan() -> None:
    frame_count = 10
    timestamps = np.arange(frame_count, dtype=np.float64) * 0.1
    points = np.full((frame_count, LANDMARK_COUNT, 2), 0.25, dtype=np.float64)
    visibility = np.ones((frame_count, LANDMARK_COUNT), dtype=np.float64)
    visibility[2:8, 2] = 0.1
    track = _make_track(points, visibility, timestamps)

    result = smooth_track(track, min_visibility=0.5, window=5)

    assert np.isnan(result.points[2:8, 2]).all()
    assert np.isfinite(result.points[0, 2]).all()
    assert np.isfinite(result.points[9, 2]).all()


def test_smooth_track_reduces_alternating_noise() -> None:
    frame_count = 21
    true_path = np.linspace(0.2, 0.8, frame_count)
    noise = np.where(np.arange(frame_count) % 2 == 0, 0.02, -0.02)
    points = np.zeros((frame_count, LANDMARK_COUNT, 2), dtype=np.float64)
    points[:, 0, 0] = true_path + noise
    points[:, 0, 1] = 0.5
    track = _make_track(points)

    result = smooth_track(track, min_visibility=0.5, window=5)

    np.testing.assert_allclose(result.points[3:-3, 0, 0], true_path[3:-3], atol=0.01)
    assert np.max(np.abs(result.points[2:-2, 0, 0] - true_path[2:-2])) < np.max(
        np.abs(points[:, 0, 0] - true_path)
    )


def test_smooth_track_keeps_shape_and_timestamps() -> None:
    frame_count = 6
    timestamps = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)
    points = np.full((frame_count, LANDMARK_COUNT, 2), 0.5, dtype=np.float64)
    track = _make_track(points, timestamps_s=timestamps, fps=10.0)

    result = smooth_track(track)

    assert result.points.shape == track.points.shape
    assert result.visibility.shape == track.visibility.shape
    assert result.fps == track.fps
    assert result.width_px == track.width_px
    assert result.height_px == track.height_px
    np.testing.assert_array_equal(result.timestamps_s, track.timestamps_s)


def test_smooth_track_rejects_invalid_window() -> None:
    points = np.full((2, LANDMARK_COUNT, 2), 0.5, dtype=np.float64)
    track = _make_track(points)

    with pytest.raises(ValueError, match="window"):
        smooth_track(track, window=0)


def test_to_pixels_scales_x_and_y_by_frame_size() -> None:
    points = np.zeros((2, LANDMARK_COUNT, 2), dtype=np.float64)
    points[:, 0, :] = [0.5, 0.25]
    track = _make_track(points, width_px=640, height_px=480)

    pixels = to_pixels(track)

    assert pixels.shape == (2, LANDMARK_COUNT, 2)
    np.testing.assert_allclose(pixels[:, 0, :], np.array([[320.0, 120.0], [320.0, 120.0]]))


def test_joint_angle_deg_is_vectorised_and_handles_degenerate_points() -> None:
    a = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [np.nan, 0.0]])
    b = np.zeros((4, 2), dtype=np.float64)
    c = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])

    result = joint_angle_deg(a, b, c)

    assert result.shape == (4,)
    assert result[0] == pytest.approx(90.0)
    assert result[1] == pytest.approx(180.0)
    assert np.isnan(result[2])
    assert np.isnan(result[3])


def test_joint_angle_deg_uses_pixel_aspect_ratio() -> None:
    points = np.zeros((1, LANDMARK_COUNT, 2), dtype=np.float64)
    # normalized vectors make a 45 degree angle; after pixel scaling it shrinks
    points[0, 0, :] = [1.0, 1.0]
    points[0, 1, :] = [0.0, 0.0]
    points[0, 2, :] = [1.0, 0.0]
    track = _make_track(points, width_px=640, height_px=480)
    pixels = to_pixels(track)

    result = joint_angle_deg(pixels[:, 0], pixels[:, 1], pixels[:, 2])

    assert result[0] == pytest.approx(np.degrees(np.arctan2(480.0, 640.0)))

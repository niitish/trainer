import numpy as np
import pytest
from numpy.typing import NDArray

from pipeline.exercises.base import RepMetrics
from pipeline.exercises.squat import Squat
from pipeline.pose import LANDMARK_COUNT, PoseTrack

WIDTH_PX = 640
HEIGHT_PX = 480
FPS = 30.0
PX_PER_CM = 2.0
FRAME_COUNT = 90

# rows: shoulder, hip, knee, ankle, toe in pixel coordinates, side view facing right.
_STANDING = np.array(
    [
        [318.0, 150.0],
        [318.0, 260.0],
        [320.0, 340.0],
        [320.0, 430.0],
        [356.0, 430.0],
    ],
    dtype=np.float64,
)
_GOOD_BOTTOM = np.array(
    [
        [275.0, 260.0],
        [275.0, 370.0],
        [350.0, 340.0],
        [320.0, 430.0],
        [356.0, 430.0],
    ],
    dtype=np.float64,
)
_SHALLOW_BOTTOM = np.array(
    [
        [305.0, 200.0],
        [305.0, 310.0],
        [340.0, 360.0],
        [320.0, 430.0],
        [356.0, 430.0],
    ],
    dtype=np.float64,
)


def _motion_factor(timestamps_s: NDArray[np.float64]) -> NDArray[np.float64]:
    factors = np.empty_like(timestamps_s)
    for index, timestamp_s in enumerate(timestamps_s):
        if timestamp_s < 0.3:
            factor = 0.7 * (1.0 - timestamp_s / 0.3)
        elif timestamp_s < 1.5:
            factor = (timestamp_s - 0.3) / 1.2
        elif timestamp_s < 2.7:
            factor = 1.0 - (timestamp_s - 1.5) / 1.2
        else:
            factor = 0.7 * (timestamp_s - 2.7) / 0.3
        factors[index] = min(1.0, max(0.0, factor))
    return factors


def _squat_track(bottom_pose: NDArray[np.float64]) -> PoseTrack:
    timestamps_s = np.arange(FRAME_COUNT, dtype=np.float64) / FPS
    factors = _motion_factor(timestamps_s)
    points = np.full((FRAME_COUNT, LANDMARK_COUNT, 2), np.nan, dtype=np.float64)
    visibility = np.ones((FRAME_COUNT, LANDMARK_COUNT), dtype=np.float64)
    scale = np.array([WIDTH_PX, HEIGHT_PX], dtype=np.float64)
    for frame_index, factor in enumerate(factors):
        pose = _STANDING + factor * (bottom_pose - _STANDING)
        shoulder = pose[0]
        hip = pose[1]
        knee = pose[2]
        ankle = pose[3]
        toe = pose[4]
        nose = shoulder + np.array([20.0, -25.0], dtype=np.float64)
        landmarks: dict[int, NDArray[np.float64]] = {
            0: nose,
            11: shoulder,
            23: hip,
            25: knee,
            27: ankle,
            31: toe,
        }
        for landmark_index, location in landmarks.items():
            points[frame_index, landmark_index] = location / scale
    return PoseTrack(
        fps=FPS,
        width_px=WIDTH_PX,
        height_px=HEIGHT_PX,
        timestamps_s=timestamps_s,
        points=points,
        visibility=visibility,
    )


def _analyze(bottom_pose: NDArray[np.float64]) -> list[RepMetrics]:
    return Squat().analyze(_squat_track(bottom_pose), px_per_cm=PX_PER_CM)


@pytest.mark.parametrize(
    ("bottom_pose", "expect_depth_issue"),
    [
        (_GOOD_BOTTOM, False),
        (_SHALLOW_BOTTOM, True),
    ],
    ids=["good-depth", "shallow-depth"],
)
def test_squat_analyze_flags_depth_on_shallow_rep(
    bottom_pose: NDArray[np.float64], expect_depth_issue: bool
) -> None:
    metrics = _analyze(bottom_pose)

    assert len(metrics) == 1
    has_depth_issue = any("depth" in issue for issue in metrics[0].issues)
    assert has_depth_issue is expect_depth_issue


def test_shallow_squat_scores_lower_than_good_depth() -> None:
    good_metrics = _analyze(_GOOD_BOTTOM)
    shallow_metrics = _analyze(_SHALLOW_BOTTOM)

    assert good_metrics[0].score == 100
    assert good_metrics[0].issues == []
    assert shallow_metrics[0].score < good_metrics[0].score


@pytest.mark.parametrize(
    ("visible_side", "expect_depth_issue"),
    [
        ("left", False),
        ("right", True),
    ],
)
def test_squat_analyze_uses_more_visible_side(visible_side: str, expect_depth_issue: bool) -> None:
    track = _squat_track(_GOOD_BOTTOM)
    shallow_track = _squat_track(_SHALLOW_BOTTOM)
    # fill the right side with shallow motion while the left keeps the good motion.
    for frame_index in range(FRAME_COUNT):
        for right_idx, left_idx in ((12, 11), (24, 23), (26, 25), (28, 27), (32, 31)):
            track.points[frame_index, right_idx] = shallow_track.points[frame_index, left_idx]
    track.visibility[:, [11, 23, 25, 27]] = 0.2
    track.visibility[:, [12, 24, 26, 28]] = 0.9
    if visible_side == "left":
        track.visibility[:, [11, 23, 25, 27]] = 0.9
        track.visibility[:, [12, 24, 26, 28]] = 0.2

    metrics = Squat().analyze(track, px_per_cm=PX_PER_CM)

    assert len(metrics) == 1
    has_depth_issue = any("depth" in issue for issue in metrics[0].issues)
    assert has_depth_issue is expect_depth_issue


def test_squat_analyze_returns_no_reps_for_static_track() -> None:
    track = _squat_track(_STANDING)

    metrics = Squat().analyze(track, px_per_cm=PX_PER_CM)

    assert metrics == []


def test_squat_signal_returns_finite_knee_angles() -> None:
    track = _squat_track(_GOOD_BOTTOM)

    signal = Squat().signal(track)

    assert signal.shape == track.timestamps_s.shape
    assert np.all(np.isfinite(signal))


def test_squat_analyze_rejects_missing_leg_landmarks() -> None:
    track = _squat_track(_GOOD_BOTTOM)
    track.visibility[:, [23, 24, 25, 26, 27, 28]] = 0.0
    track.points[:, [23, 24, 25, 26, 27, 28]] = np.nan

    with pytest.raises(ValueError, match="side view with hips, knees and ankles visible"):
        Squat().analyze(track, px_per_cm=PX_PER_CM)


def test_shallow_squat_penalty_matches_declared_depth_rule() -> None:
    metrics = _analyze(_SHALLOW_BOTTOM)
    rules_by_name = {rule.name: rule for rule in Squat.rules}
    penalties = metrics[0].penalties

    assert penalties
    assert all(penalty.rule_name in rules_by_name for penalty in penalties)
    depth_penalty = next(penalty for penalty in penalties if penalty.rule_name == "squat_depth")
    depth_rule = rules_by_name["squat_depth"]
    assert depth_penalty.points_lost == depth_rule.penalty
    assert depth_penalty.target == depth_rule.target
    assert depth_penalty.measured is not None
    assert depth_penalty.measured > depth_rule.target
    assert metrics[0].score == max(0, 100 - sum(penalty.points_lost for penalty in penalties))

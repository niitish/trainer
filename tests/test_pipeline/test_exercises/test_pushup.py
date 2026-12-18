"""tests for push-up rep analysis."""

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from pipeline.exercises.pushup import Pushup
from pipeline.pose import PoseTrack

FPS = 10.0
WIDTH_PX = 1000
HEIGHT_PX = 600
LANDMARK_COUNT = 33

LEFT_SHOULDER = 11
LEFT_ELBOW = 13
LEFT_WRIST = 15
LEFT_HIP = 23
LEFT_KNEE = 25
LEFT_ANKLE = 27
RIGHT_SHOULDER = 12
RIGHT_ELBOW = 14
RIGHT_WRIST = 16
RIGHT_HIP = 24
RIGHT_KNEE = 26
RIGHT_ANKLE = 28


def _arm_points(
    shoulder: NDArray[np.float64], elbow_angle_deg: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    upper_angle_rad = math.radians(60.0)
    elbow = shoulder + 60.0 * np.array(
        [math.cos(upper_angle_rad), math.sin(upper_angle_rad)], dtype=np.float64
    )
    forearm_angle_rad = upper_angle_rad + math.pi - math.radians(elbow_angle_deg)
    wrist = elbow + 60.0 * np.array(
        [math.cos(forearm_angle_rad), math.sin(forearm_angle_rad)], dtype=np.float64
    )
    return elbow, wrist


def _make_pose_track(bottom_angle_deg: float, sag_px: float) -> PoseTrack:
    anchor_times_s = np.array(
        [0.0, 0.5, 0.8, 2.3, 2.5, 4.0, 4.8, 6.3, 6.5, 8.0, 8.8, 9.2, 10.0],
        dtype=np.float64,
    )
    anchor_angles_deg = np.array(
        [
            140.0,
            170.0,
            170.0,
            bottom_angle_deg,
            bottom_angle_deg,
            170.0,
            170.0,
            bottom_angle_deg,
            bottom_angle_deg,
            170.0,
            170.0,
            140.0,
            140.0,
        ],
        dtype=np.float64,
    )
    frame_count = round(10.0 * FPS) + 1
    timestamps_s = np.arange(frame_count, dtype=np.float64) / FPS
    angles_deg = np.interp(timestamps_s, anchor_times_s, anchor_angles_deg)
    points_px = np.full((frame_count, LANDMARK_COUNT, 2), 500.0, dtype=np.float64)
    visibility = np.zeros((frame_count, LANDMARK_COUNT), dtype=np.float64)
    for frame_index, angle_deg in enumerate(angles_deg):
        depth_fraction = (170.0 - float(angle_deg)) / (170.0 - bottom_angle_deg)
        shoulder = np.array([400.0, 250.0 + 60.0 * depth_fraction], dtype=np.float64)
        ankle = np.array([760.0, 300.0], dtype=np.float64)
        line = ankle - shoulder
        line_length = float(np.hypot(line[0], line[1]))
        normal = np.array([-line[1], line[0]], dtype=np.float64) / line_length
        hip = shoulder + 0.5 * line + sag_px * normal
        knee = shoulder + 0.75 * line + 0.5 * sag_px * normal
        elbow, wrist = _arm_points(shoulder, float(angle_deg))
        landmarks = {
            LEFT_SHOULDER: shoulder,
            LEFT_ELBOW: elbow,
            LEFT_WRIST: wrist,
            LEFT_HIP: hip,
            LEFT_KNEE: knee,
            LEFT_ANKLE: ankle,
        }
        for landmark_index, point in landmarks.items():
            points_px[frame_index, landmark_index] = point
            visibility[frame_index, landmark_index] = 0.95
    scale = np.array([WIDTH_PX, HEIGHT_PX], dtype=np.float64)
    return PoseTrack(
        fps=FPS,
        width_px=WIDTH_PX,
        height_px=HEIGHT_PX,
        timestamps_s=timestamps_s,
        points=points_px / scale,
        visibility=visibility,
    )


@pytest.mark.parametrize(
    ("bottom_angle_deg", "sag_px", "expected_issues", "expected_score"),
    [
        (85.0, 0.0, [], 100),
        (130.0, 60.0, ["elbow depth too shallow", "hip sag"], 55),
    ],
    ids=["full-depth-straight-body", "half-reps-sagging-hips"],
)
def test_analyze_splits_and_grades_pushup_reps(
    bottom_angle_deg: float,
    sag_px: float,
    expected_issues: list[str],
    expected_score: int,
) -> None:
    track = _make_pose_track(bottom_angle_deg, sag_px)
    metrics = Pushup().analyze(track, px_per_cm=2.0)
    expected_keys = {
        "elbow_depth_deg",
        "body_line_deg",
        "lockout_deg",
        "descent_s",
        "ascent_s",
        "tempo_s",
        "ascent_speed_mps",
    }
    assert len(metrics) == 2
    for index, rep_metrics in enumerate(metrics):
        assert rep_metrics.rep.index == index
        assert rep_metrics.issues == expected_issues
        assert rep_metrics.score == expected_score
        assert set(rep_metrics.values) == expected_keys
        assert rep_metrics.values["elbow_depth_deg"] == pytest.approx(bottom_angle_deg, abs=1.0)
        assert rep_metrics.values["lockout_deg"] == pytest.approx(170.0, abs=1.0)
        assert rep_metrics.values["tempo_s"] > 1.0
        assert rep_metrics.values["ascent_speed_mps"] > 0.0
        if sag_px == 0.0:
            assert abs(rep_metrics.values["body_line_deg"]) < 1.0
        else:
            assert rep_metrics.values["body_line_deg"] > 10.0


def test_full_form_scores_higher_than_half_sagging_reps() -> None:
    full_metrics = Pushup().analyze(_make_pose_track(85.0, 0.0), px_per_cm=2.0)
    half_metrics = Pushup().analyze(_make_pose_track(130.0, 60.0), px_per_cm=2.0)
    assert min(rep.score for rep in full_metrics) > max(rep.score for rep in half_metrics)


def test_pushup_signal_returns_elbow_angle_series() -> None:
    track = _make_pose_track(85.0, 0.0)

    signal = Pushup().signal(track)

    assert signal.shape == track.timestamps_s.shape
    assert np.all(np.isfinite(signal))
    assert float(np.min(signal)) == pytest.approx(85.0, abs=1.0)


def test_pushup_analyze_rejects_missing_arm_landmarks() -> None:
    track = _make_pose_track(85.0, 0.0)
    track.visibility[:, :] = 0.0

    with pytest.raises(ValueError, match="shoulders, elbows and wrists visible"):
        Pushup().analyze(track, px_per_cm=2.0)


def test_analyze_picks_the_more_visible_side() -> None:
    track = _make_pose_track(85.0, 0.0)
    points = track.points.copy()
    visibility = track.visibility.copy()
    left_to_right = [
        (LEFT_SHOULDER, RIGHT_SHOULDER),
        (LEFT_ELBOW, RIGHT_ELBOW),
        (LEFT_WRIST, RIGHT_WRIST),
        (LEFT_HIP, RIGHT_HIP),
        (LEFT_KNEE, RIGHT_KNEE),
        (LEFT_ANKLE, RIGHT_ANKLE),
    ]
    for left_index, right_index in left_to_right:
        points[:, right_index] = points[:, left_index]
        visibility[:, right_index] = 0.99
        points[:, left_index] = np.nan
        visibility[:, left_index] = 0.05
    mirrored = PoseTrack(
        fps=track.fps,
        width_px=track.width_px,
        height_px=track.height_px,
        timestamps_s=track.timestamps_s.copy(),
        points=points,
        visibility=visibility,
    )
    metrics = Pushup().analyze(mirrored, px_per_cm=2.0)
    assert len(metrics) == 2
    assert all(not rep_metrics.issues for rep_metrics in metrics)


def test_pushup_penalties_match_declared_rules() -> None:
    metrics = Pushup().analyze(_make_pose_track(130.0, 60.0), px_per_cm=2.0)
    rules_by_name = {rule.name: rule for rule in Pushup.rules}

    assert len(metrics) == 2
    for rep_metrics in metrics:
        assert [penalty.rule_name for penalty in rep_metrics.penalties] == [
            "elbow_depth",
            "body_line",
        ]
        for penalty in rep_metrics.penalties:
            rule = rules_by_name[penalty.rule_name]
            assert penalty.points_lost == rule.penalty
            assert penalty.target == rule.target
        assert rep_metrics.score == 100 - sum(
            penalty.points_lost for penalty in rep_metrics.penalties
        )

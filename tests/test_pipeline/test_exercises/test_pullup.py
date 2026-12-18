import numpy as np
import pytest

from pipeline.exercises import pullup
from pipeline.exercises.pullup import Pullup
from pipeline.pose import PoseTrack

WIDTH_PX = 200
HEIGHT_PX = 400
PX_PER_CM = 2.0
BAR_Y_PX = 60.0
SHOULDER_X_LEFT_PX = 85.0
SHOULDER_X_RIGHT_PX = 115.0
SHOULDER_DROP_PX = 140.0
PERIOD_S = 2.0
HANG_AT_S = 0.5


def _make_track(
    *,
    rep_count: int = 2,
    chin_clears: bool = True,
    full_hang: bool = True,
    swing_px: float = 2.0,
    fps: float = 30.0,
) -> PoseTrack:
    """synthetic front-view pull-up with wrists fixed on the bar."""
    duration_s = rep_count * PERIOD_S + 1.0
    frame_count = round(duration_s * fps) + 1
    timestamps_s = np.arange(frame_count, dtype=np.float64) / fps
    phase = 2.0 * np.pi * (timestamps_s - HANG_AT_S) / PERIOD_S
    pull_fraction = 0.5 - 0.5 * np.cos(phase)

    shoulder_y_px = 200.0 - 70.0 * pull_fraction
    arm_length_px = 70.05 if full_hang else 75.0
    chord_px = shoulder_y_px - BAR_Y_PX
    elbow_offset_px = np.sqrt(arm_length_px**2 - (chord_px / 2.0) ** 2)
    elbow_y_px = (shoulder_y_px + BAR_Y_PX) / 2.0
    nose_offset_px = 85.0 if chin_clears else 70.0
    nose_y_px = shoulder_y_px - nose_offset_px
    hip_center_x_px = 100.0 + swing_px * np.sin(phase)
    hip_y_px = shoulder_y_px + 60.0

    points_px = np.empty((frame_count, 33, 2), dtype=np.float64)
    points_px[:, :, 0] = 100.0
    points_px[:, :, 1] = 200.0

    points_px[:, pullup.NOSE, 0] = 100.0
    points_px[:, pullup.NOSE, 1] = nose_y_px

    points_px[:, pullup.LEFT_SHOULDER, 0] = SHOULDER_X_LEFT_PX
    points_px[:, pullup.LEFT_SHOULDER, 1] = shoulder_y_px
    points_px[:, pullup.RIGHT_SHOULDER, 0] = SHOULDER_X_RIGHT_PX
    points_px[:, pullup.RIGHT_SHOULDER, 1] = shoulder_y_px

    points_px[:, pullup.LEFT_ELBOW, 0] = SHOULDER_X_LEFT_PX - elbow_offset_px
    points_px[:, pullup.LEFT_ELBOW, 1] = elbow_y_px
    points_px[:, pullup.RIGHT_ELBOW, 0] = SHOULDER_X_RIGHT_PX + elbow_offset_px
    points_px[:, pullup.RIGHT_ELBOW, 1] = elbow_y_px

    points_px[:, pullup.LEFT_WRIST, 0] = SHOULDER_X_LEFT_PX
    points_px[:, pullup.LEFT_WRIST, 1] = BAR_Y_PX
    points_px[:, pullup.RIGHT_WRIST, 0] = SHOULDER_X_RIGHT_PX
    points_px[:, pullup.RIGHT_WRIST, 1] = BAR_Y_PX

    points_px[:, pullup.LEFT_HIP, 0] = hip_center_x_px - 15.0
    points_px[:, pullup.LEFT_HIP, 1] = hip_y_px
    points_px[:, pullup.RIGHT_HIP, 0] = hip_center_x_px + 15.0
    points_px[:, pullup.RIGHT_HIP, 1] = hip_y_px

    points = points_px / np.array([WIDTH_PX, HEIGHT_PX], dtype=np.float64)
    visibility = np.ones((frame_count, 33), dtype=np.float64)
    return PoseTrack(
        fps=fps,
        width_px=WIDTH_PX,
        height_px=HEIGHT_PX,
        timestamps_s=timestamps_s,
        points=points,
        visibility=visibility,
    )


@pytest.mark.parametrize(
    ("chin_clears", "expected_issues", "expected_score"),
    [
        (True, [], 100),
        (False, [pullup.CHIN_ISSUE], 100 - pullup.CHIN_BAR_PENALTY),
    ],
)
def test_analyze_scores_chin_over_bar(
    chin_clears: bool,
    expected_issues: list[str],
    expected_score: int,
) -> None:
    track = _make_track(rep_count=2, chin_clears=chin_clears)

    metrics = Pullup().analyze(track, px_per_cm=PX_PER_CM)

    assert len(metrics) == 2
    assert [metric.rep.index for metric in metrics] == [0, 1]
    for metric in metrics:
        assert metric.issues == expected_issues
        assert metric.score == expected_score
        clearance_cm = metric.values["chin_clearance_cm"]
        if chin_clears:
            assert clearance_cm > 0.0
        else:
            assert clearance_cm < 0.0


def test_analyze_scores_cleared_chin_higher_than_missed_chin() -> None:
    good_metrics = Pullup().analyze(_make_track(chin_clears=True), px_per_cm=PX_PER_CM)
    bad_metrics = Pullup().analyze(_make_track(chin_clears=False), px_per_cm=PX_PER_CM)

    good_score = min(metric.score for metric in good_metrics)
    bad_score = max(metric.score for metric in bad_metrics)
    assert good_score > bad_score


def test_analyze_flags_incomplete_hang() -> None:
    track = _make_track(full_hang=False)

    metrics = Pullup().analyze(track, px_per_cm=PX_PER_CM)

    assert len(metrics) == 2
    for metric in metrics:
        assert metric.issues == [pullup.FULL_HANG_ISSUE]
        assert metric.values["full_hang_elbow_deg"] < pullup.FULL_HANG_MIN_ELBOW_DEG
        assert metric.score == 100 - pullup.FULL_HANG_PENALTY


def test_analyze_flags_excessive_body_swing() -> None:
    track = _make_track(swing_px=20.0)

    metrics = Pullup().analyze(track, px_per_cm=PX_PER_CM)

    assert len(metrics) == 2
    for metric in metrics:
        assert metric.issues == [pullup.BODY_SWING_ISSUE]
        assert metric.values["hip_swing_cm"] > pullup.MAX_HIP_SWING_CM
        assert metric.score == 100 - pullup.BODY_SWING_PENALTY


def test_analyze_reports_tempo_and_average_pull_speed() -> None:
    track = _make_track(rep_count=1)

    metrics = Pullup().analyze(track, px_per_cm=PX_PER_CM)

    assert len(metrics) == 1
    values = metrics[0].values
    assert values["tempo_s"] == pytest.approx(PERIOD_S, abs=0.1)
    assert values["pull_s"] == pytest.approx(PERIOD_S / 2.0, abs=0.1)
    assert values["lower_s"] == pytest.approx(PERIOD_S / 2.0, abs=0.1)
    assert values["avg_pull_speed_mps"] > 0.0
    assert metrics[0].issues == []


def test_analyze_rejects_non_positive_px_per_cm() -> None:
    track = _make_track(rep_count=1)

    with pytest.raises(ValueError, match="px_per_cm"):
        Pullup().analyze(track, px_per_cm=0.0)


def test_pullup_signal_returns_elbow_angle_series() -> None:
    track = _make_track(rep_count=1)

    signal = Pullup().signal(track)

    assert signal.shape == track.timestamps_s.shape
    assert np.all(np.isfinite(signal))


def test_pullup_analyze_rejects_missing_arm_landmarks() -> None:
    track = _make_track(rep_count=1)
    track.visibility[:, :] = 0.0

    with pytest.raises(ValueError, match="shoulders, elbows and wrists visible"):
        Pullup().analyze(track, px_per_cm=PX_PER_CM)


def test_missed_chin_penalty_matches_declared_rule() -> None:
    metrics = Pullup().analyze(_make_track(rep_count=1, chin_clears=False), px_per_cm=PX_PER_CM)
    rules_by_name = {rule.name: rule for rule in Pullup.rules}

    assert len(metrics) == 1
    assert [penalty.rule_name for penalty in metrics[0].penalties] == ["chin_over_bar"]
    penalty = metrics[0].penalties[0]
    rule = rules_by_name["chin_over_bar"]
    assert penalty.points_lost == pullup.CHIN_BAR_PENALTY
    assert penalty.points_lost == rule.penalty
    assert penalty.target == rule.target
    assert penalty.measured is not None
    assert penalty.measured < rule.target
    assert metrics[0].score == 100 - penalty.points_lost

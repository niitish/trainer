"""pull-up rep analysis from pose landmarks."""

import math

import numpy as np
from numpy.typing import NDArray

from pipeline import calibrate, reps
from pipeline.exercises.base import (
    Penalty,
    RepMetrics,
    Rule,
    evaluate_rule,
    landmarks_are_visible,
)
from pipeline.pose import PoseTrack
from pipeline.smooth import joint_angle_deg, to_pixels

NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24

# the bar is not a landmark, so wrists stay on the bar and their median y is the bar height
CHIN_BELOW_NOSE_CM = 5.0
FULL_HANG_MIN_ELBOW_DEG = 155.0  # 5 deg slack for landmark noise
MAX_HIP_SWING_CM = 12.0
MIN_ELBOW_PROMINENCE_DEG = 30.0
MIN_REP_DURATION_S = 0.8

CHIN_BAR_PENALTY = 30
FULL_HANG_PENALTY = 25
BODY_SWING_PENALTY = 20

CHIN_ISSUE = "chin stayed below the bar"
FULL_HANG_ISSUE = "did not reach a full hang"
BODY_SWING_ISSUE = "excessive body swing"

RULES: tuple[Rule, ...] = (
    Rule(
        name="chin_over_bar",
        metric_key="chin_clearance_cm",
        comparison="min",
        target=0.0,
        unit="cm",
        penalty=CHIN_BAR_PENALTY,
        cue="pull higher until your chin clears the bar",
    ),
    Rule(
        name="full_hang",
        metric_key="full_hang_elbow_deg",
        comparison="min",
        target=FULL_HANG_MIN_ELBOW_DEG,
        unit="deg",
        penalty=FULL_HANG_PENALTY,
        cue="lower all the way down to straight arms between reps",
    ),
    Rule(
        name="body_swing",
        metric_key="hip_swing_cm",
        comparison="max",
        target=MAX_HIP_SWING_CM,
        unit="cm",
        penalty=BODY_SWING_PENALTY,
        cue="brace your core and keep your hips still",
    ),
)

_RULE_ISSUES: dict[str, str] = {
    "chin_over_bar": CHIN_ISSUE,
    "full_hang": FULL_HANG_ISSUE,
    "body_swing": BODY_SWING_ISSUE,
}


class Pullup:
    """grades pull-ups from a front or side view."""

    name = "pullup"
    rules: tuple[Rule, ...] = RULES

    def signal(self, track: PoseTrack) -> NDArray[np.float64]:
        """per-frame elbow angle in degrees, averaging both sides."""
        return _elbow_angle_deg(to_pixels(track))

    def analyze(self, track: PoseTrack, px_per_cm: float) -> list[RepMetrics]:
        """split the track into reps and measure each rep."""
        if not math.isfinite(px_per_cm) or px_per_cm <= 0:
            raise ValueError(f"px_per_cm must be positive, got {px_per_cm}")
        left_visible = landmarks_are_visible(track, (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST))
        right_visible = landmarks_are_visible(track, (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST))
        if not (left_visible or right_visible):
            raise ValueError(
                "pullup needs shoulders, elbows and wrists visible; "
                "could not track them in this video"
            )
        points_px = to_pixels(track)
        bar_y_px = _infer_bar_y_px(points_px)
        elbow_deg = self.signal(track)
        shoulders_px = _nan_safe_midpoint(points_px[:, LEFT_SHOULDER], points_px[:, RIGHT_SHOULDER])
        pull_speed_mps = calibrate.speed_mps(shoulders_px, track.timestamps_s, px_per_cm)
        hips_x_px = _nan_safe_midpoint(points_px[:, LEFT_HIP, 0], points_px[:, RIGHT_HIP, 0])
        split = reps.split_reps(
            elbow_deg,
            track.timestamps_s,
            min_prominence=MIN_ELBOW_PROMINENCE_DEG,
            min_rep_duration_s=MIN_REP_DURATION_S,
            extreme="min",
        )
        return [
            _measure_rep(
                rep,
                points_px,
                hips_x_px,
                elbow_deg,
                pull_speed_mps,
                bar_y_px,
                px_per_cm,
            )
            for rep in split
        ]


def _infer_bar_y_px(points_px: NDArray[np.float64]) -> float:
    """estimate bar height in pixels from the median wrist y."""
    wrist_y = np.concatenate([points_px[:, LEFT_WRIST, 1], points_px[:, RIGHT_WRIST, 1]])
    usable = wrist_y[np.isfinite(wrist_y)]
    if usable.size == 0:
        raise ValueError("no usable wrist landmarks to infer bar height")
    return float(np.median(usable))


def _elbow_angle_deg(points_px: NDArray[np.float64]) -> NDArray[np.float64]:
    """average left and right elbow angles, ignoring a missing side."""
    left_deg = joint_angle_deg(
        points_px[:, LEFT_SHOULDER],
        points_px[:, LEFT_ELBOW],
        points_px[:, LEFT_WRIST],
    )
    right_deg = joint_angle_deg(
        points_px[:, RIGHT_SHOULDER],
        points_px[:, RIGHT_ELBOW],
        points_px[:, RIGHT_WRIST],
    )
    return _nan_safe_midpoint(left_deg, right_deg)


def _nan_safe_midpoint(
    left: NDArray[np.float64], right: NDArray[np.float64]
) -> NDArray[np.float64]:
    """average two sides per coordinate, using the finite side when the other is NaN."""
    stack = np.stack([left, right], axis=0)
    finite = np.isfinite(stack)
    count = np.sum(finite, axis=0)
    total = np.sum(np.where(finite, stack, 0.0), axis=0)
    midpoint = np.full(total.shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=midpoint, where=count > 0)
    return midpoint


def _measure_rep(
    rep: reps.Rep,
    points_px: NDArray[np.float64],
    hips_x_px: NDArray[np.float64],
    elbow_deg: NDArray[np.float64],
    pull_speed_mps: NDArray[np.float64],
    bar_y_px: float,
    px_per_cm: float,
) -> RepMetrics:
    """measure one rep and apply the form rules."""
    nose_y_px = float(points_px[rep.bottom_idx, NOSE, 1])
    chin_y_px = nose_y_px + CHIN_BELOW_NOSE_CM * px_per_cm
    chin_clearance_cm = (bar_y_px - chin_y_px) / px_per_cm

    rep_elbow_deg = elbow_deg[rep.start_idx : rep.end_idx + 1]
    finite_elbows = rep_elbow_deg[np.isfinite(rep_elbow_deg)]
    full_hang_elbow_deg = float(np.max(finite_elbows)) if finite_elbows.size > 0 else math.nan

    rep_hip_x_px = hips_x_px[rep.start_idx : rep.end_idx + 1]
    finite_hip_x = rep_hip_x_px[np.isfinite(rep_hip_x_px)]
    hip_swing_cm = (
        float(np.max(finite_hip_x) - np.min(finite_hip_x)) / px_per_cm
        if finite_hip_x.size > 0
        else math.nan
    )

    pull_s, lower_s = reps.rep_tempo_s(rep)
    pull_phase_speed = pull_speed_mps[rep.start_idx : rep.bottom_idx + 1]
    finite_speed = pull_phase_speed[np.isfinite(pull_phase_speed)]
    avg_pull_speed_mps = float(np.mean(finite_speed)) if finite_speed.size > 0 else math.nan

    values = {
        "chin_clearance_cm": chin_clearance_cm,
        "full_hang_elbow_deg": full_hang_elbow_deg,
        "hip_swing_cm": hip_swing_cm,
        "tempo_s": pull_s + lower_s,
        "pull_s": pull_s,
        "lower_s": lower_s,
        "avg_pull_speed_mps": avg_pull_speed_mps,
    }
    issues: list[str] = []
    penalties: list[Penalty] = []
    for rule in RULES:
        rule_penalty = evaluate_rule(rule, values[rule.metric_key], missing_fails=True)
        if rule_penalty is not None:
            issues.append(_RULE_ISSUES[rule.name])
            penalties.append(rule_penalty)
    points_lost = sum(penalty.points_lost for penalty in penalties)
    score = max(0, min(100, 100 - points_lost))
    return RepMetrics(rep=rep, values=values, issues=issues, score=score, penalties=penalties)

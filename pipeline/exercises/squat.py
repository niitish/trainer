"""squat form analysis from a side-view pose track."""

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from pipeline import reps
from pipeline.exercises.base import (
    Penalty,
    RepMetrics,
    Rule,
    evaluate_rule,
    landmarks_are_visible,
    visible_coverage,
)
from pipeline.pose import PoseTrack
from pipeline.reps import Rep
from pipeline.smooth import joint_angle_deg, to_pixels

NOSE = 0
LEFT_SHOULDER = 11
LEFT_ELBOW = 13
LEFT_WRIST = 15
LEFT_HIP = 23
LEFT_KNEE = 25
LEFT_ANKLE = 27
LEFT_FOOT_INDEX = 31
RIGHT_SHOULDER = 12
RIGHT_ELBOW = 14
RIGHT_WRIST = 16
RIGHT_HIP = 24
RIGHT_KNEE = 26
RIGHT_ANKLE = 28
RIGHT_FOOT_INDEX = 32

SideName = Literal["left", "right"]

REP_MIN_PROMINENCE_DEG = 20.0
MIN_REP_DURATION_S = 0.8

DEPTH_KNEE_ANGLE_MAX_DEG = 100.0
HIP_BELOW_KNEE_MIN_CM = 0.0
BACK_ANGLE_MAX_DEG = 35.0
KNEE_FORWARD_MAX_CM = 5.0
MIN_TEMPO_PHASE_S = 0.3

DEPTH_PENALTY = 20
HIP_BELOW_KNEE_PENALTY = 15
BACK_ANGLE_PENALTY = 20
KNEE_FORWARD_PENALTY = 10
TEMPO_PENALTY = 5

MAX_SCORE = 100

RULES: tuple[Rule, ...] = (
    Rule(
        name="squat_depth",
        metric_key="min_knee_angle_deg",
        comparison="max",
        target=DEPTH_KNEE_ANGLE_MAX_DEG,
        unit="deg",
        penalty=DEPTH_PENALTY,
        cue="squat deeper for full depth",
    ),
    Rule(
        name="hip_below_knee",
        metric_key="hip_below_knee_cm",
        comparison="min",
        target=HIP_BELOW_KNEE_MIN_CM,
        unit="cm",
        penalty=HIP_BELOW_KNEE_PENALTY,
        cue="lower hips below knees",
    ),
    Rule(
        name="back_angle",
        metric_key="back_angle_deg",
        comparison="max",
        target=BACK_ANGLE_MAX_DEG,
        unit="deg",
        penalty=BACK_ANGLE_PENALTY,
        cue="keep torso more upright",
    ),
    Rule(
        name="knee_forward",
        metric_key="knee_forward_cm",
        comparison="max",
        target=KNEE_FORWARD_MAX_CM,
        unit="cm",
        penalty=KNEE_FORWARD_PENALTY,
        cue="keep knees behind toes",
    ),
    Rule(
        name="tempo",
        metric_key="tempo_phase_s",
        comparison="min",
        target=MIN_TEMPO_PHASE_S,
        unit="s",
        penalty=TEMPO_PENALTY,
        cue="control tempo through the rep",
    ),
)

_SIDE_INDICES: dict[SideName, tuple[int, int, int, int]] = {
    "left": (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
    "right": (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
}
_SIDE_FOOT_INDEX: dict[SideName, int] = {
    "left": LEFT_FOOT_INDEX,
    "right": RIGHT_FOOT_INDEX,
}


class Squat:
    """side-view squat analysis: depth, back angle, knee tracking and tempo."""

    name: str = "squat"
    rules: tuple[Rule, ...] = RULES

    def signal(self, track: PoseTrack) -> NDArray[np.float64]:
        """per-frame knee angle in degrees for the more visible side."""
        points_px = to_pixels(track)
        side = _more_visible_side(track)
        _, hip_idx, knee_idx, ankle_idx = _SIDE_INDICES[side]
        return joint_angle_deg(
            points_px[:, hip_idx],
            points_px[:, knee_idx],
            points_px[:, ankle_idx],
        )

    def analyze(self, track: PoseTrack, px_per_cm: float) -> list[RepMetrics]:
        """split the track into squat reps and grade each rep against the rules."""
        if not math.isfinite(px_per_cm) or px_per_cm <= 0.0:
            raise ValueError(f"px_per_cm must be positive, got {px_per_cm}")
        if track.timestamps_s.size == 0:
            return []
        side = _more_visible_side(track)
        shoulder_idx, hip_idx, knee_idx, ankle_idx = _SIDE_INDICES[side]
        if not landmarks_are_visible(track, (hip_idx, knee_idx, ankle_idx)):
            raise ValueError(
                "squat needs a side view with hips, knees and ankles visible; "
                "could not track them in this video"
            )
        points_px = to_pixels(track)
        foot_idx = _SIDE_FOOT_INDEX[side]
        knee_angle_deg = self.signal(track)
        rep_list = reps.split_reps(
            knee_angle_deg,
            track.timestamps_s,
            min_prominence=REP_MIN_PROMINENCE_DEG,
            min_rep_duration_s=MIN_REP_DURATION_S,
            extreme="min",
        )
        if not rep_list:
            return []
        foot_usable = _foot_index_usable(points_px, foot_idx, ankle_idx, hip_idx)
        forward_sign = _forward_sign(points_px, foot_idx, ankle_idx, hip_idx, foot_usable)
        toe_x_series = points_px[:, foot_idx, 0] if foot_usable else points_px[:, ankle_idx, 0]
        return [
            _analyze_rep(
                rep,
                points_px=points_px,
                knee_angle_deg=knee_angle_deg,
                px_per_cm=px_per_cm,
                shoulder_idx=shoulder_idx,
                hip_idx=hip_idx,
                knee_idx=knee_idx,
                forward_sign=forward_sign,
                toe_x_series=toe_x_series,
            )
            for rep in rep_list
        ]


def _more_visible_side(track: PoseTrack) -> SideName:
    left_score = _side_score(track, "left")
    right_score = _side_score(track, "right")
    if left_score >= right_score:
        return "left"
    return "right"


def _side_score(track: PoseTrack, side: SideName) -> tuple[float, float]:
    _, hip_idx, knee_idx, ankle_idx = _SIDE_INDICES[side]
    indices = (hip_idx, knee_idx, ankle_idx)
    coverage = visible_coverage(track, indices)
    visibility = track.visibility[:, list(indices)]
    finite_visibility = visibility[np.isfinite(visibility)]
    if finite_visibility.size == 0:
        return coverage, 0.0
    return coverage, float(np.mean(finite_visibility))


def _foot_index_usable(
    points_px: NDArray[np.float64], foot_idx: int, ankle_idx: int, hip_idx: int
) -> bool:
    foot = points_px[:, foot_idx]
    ankle = points_px[:, ankle_idx]
    both = np.isfinite(foot).all(axis=1) & np.isfinite(ankle).all(axis=1)
    if not both.any():
        return False
    separation = np.hypot(
        foot[both, 0] - ankle[both, 0],
        foot[both, 1] - ankle[both, 1],
    )
    median_separation = float(np.median(separation))
    if median_separation < 1.0:
        return False
    hip = points_px[:, hip_idx]
    hip_ankle = np.isfinite(hip).all(axis=1) & np.isfinite(ankle).all(axis=1)
    if not hip_ankle.any():
        return True
    leg_length = np.hypot(
        hip[hip_ankle, 0] - ankle[hip_ankle, 0],
        hip[hip_ankle, 1] - ankle[hip_ankle, 1],
    )
    median_leg = float(np.median(leg_length))
    if not math.isfinite(median_leg) or median_leg <= 0.0:
        return True
    return median_separation <= 0.45 * median_leg


def _forward_sign(
    points_px: NDArray[np.float64],
    foot_idx: int,
    ankle_idx: int,
    hip_idx: int,
    foot_usable: bool,
) -> float:
    if foot_usable:
        toe_x = points_px[:, foot_idx, 0]
        ankle_x = points_px[:, ankle_idx, 0]
        foot_delta = toe_x - ankle_x
        finite = np.isfinite(foot_delta)
        if finite.any():
            median_delta = float(np.median(foot_delta[finite]))
            if abs(median_delta) > 1.0:
                return 1.0 if median_delta > 0.0 else -1.0
    nose_x = points_px[:, NOSE, 0]
    hip_x = points_px[:, hip_idx, 0]
    nose_delta = nose_x - hip_x
    finite = np.isfinite(nose_delta)
    if finite.any():
        median_delta = float(np.median(nose_delta[finite]))
        if abs(median_delta) > 1.0:
            return 1.0 if median_delta > 0.0 else -1.0
    return 1.0


def _analyze_rep(
    rep: Rep,
    *,
    points_px: NDArray[np.float64],
    knee_angle_deg: NDArray[np.float64],
    px_per_cm: float,
    shoulder_idx: int,
    hip_idx: int,
    knee_idx: int,
    forward_sign: float,
    toe_x_series: NDArray[np.float64],
) -> RepMetrics:
    bottom_idx = rep.bottom_idx
    knee_slice = knee_angle_deg[rep.start_idx : rep.end_idx + 1]
    finite_angles = knee_slice[np.isfinite(knee_slice)]
    min_knee_angle_deg = float(np.min(finite_angles)) if finite_angles.size > 0 else math.nan

    hip_bottom = points_px[bottom_idx, hip_idx]
    knee_bottom = points_px[bottom_idx, knee_idx]
    shoulder_bottom = points_px[bottom_idx, shoulder_idx]
    hip_below_knee_cm = _y_delta_cm(
        float(hip_bottom[1]),
        float(knee_bottom[1]),
        px_per_cm,
    )
    back_angle_deg = _torso_lean_deg(shoulder_bottom, hip_bottom)
    knee_forward_cm = _knee_forward_cm(
        float(knee_bottom[0]),
        float(toe_x_series[bottom_idx]),
        px_per_cm,
        forward_sign,
    )
    descent_s, ascent_s = reps.rep_tempo_s(rep)
    hip_end = points_px[rep.end_idx, hip_idx]
    ascent_speed_mps = _ascent_speed_mps(
        float(hip_bottom[1]),
        float(hip_end[1]),
        px_per_cm,
        ascent_s,
    )

    values: dict[str, float] = {
        "min_knee_angle_deg": min_knee_angle_deg,
        "hip_below_knee_cm": hip_below_knee_cm,
        "back_angle_deg": back_angle_deg,
        "knee_forward_cm": knee_forward_cm,
        "descent_s": float(descent_s),
        "ascent_s": float(ascent_s),
        "tempo_phase_s": float(min(descent_s, ascent_s)),
        "ascent_speed_mps": ascent_speed_mps,
    }

    issues: list[str] = []
    penalties: list[Penalty] = []
    rep_cue = f"rep {rep.index + 1}"
    for rule in RULES:
        rule_penalty = evaluate_rule(rule, values[rule.metric_key])
        if rule_penalty is not None:
            issues.append(f"{rep_cue}: {rule.cue}")
            penalties.append(rule_penalty)
    penalty_total = sum(rule_penalty.points_lost for rule_penalty in penalties)
    score = max(0, min(MAX_SCORE, MAX_SCORE - penalty_total))
    return RepMetrics(rep=rep, values=values, issues=issues, score=score, penalties=penalties)


def _y_delta_cm(top_y: float, bottom_y: float, px_per_cm: float) -> float:
    if not (math.isfinite(top_y) and math.isfinite(bottom_y)):
        return math.nan
    return (top_y - bottom_y) / px_per_cm


def _torso_lean_deg(shoulder_px: NDArray[np.float64], hip_px: NDArray[np.float64]) -> float:
    delta_x = float(shoulder_px[0] - hip_px[0])
    delta_y = float(shoulder_px[1] - hip_px[1])
    if not (math.isfinite(delta_x) and math.isfinite(delta_y)):
        return math.nan
    if delta_x == 0.0 and delta_y == 0.0:
        return math.nan
    return math.degrees(math.atan2(abs(delta_x), abs(delta_y)))


def _knee_forward_cm(knee_x: float, toe_x: float, px_per_cm: float, forward_sign: float) -> float:
    if not (math.isfinite(knee_x) and math.isfinite(toe_x)):
        return math.nan
    return forward_sign * (knee_x - toe_x) / px_per_cm


def _ascent_speed_mps(
    hip_y_bottom: float, hip_y_end: float, px_per_cm: float, ascent_s: float
) -> float:
    if not (math.isfinite(hip_y_bottom) and math.isfinite(hip_y_end)):
        return math.nan
    if not math.isfinite(ascent_s) or ascent_s <= 0.0:
        return math.nan
    rise_m = (hip_y_bottom - hip_y_end) / px_per_cm / 100.0
    return max(0.0, rise_m / ascent_s)

"""push-up form analysis from a side view pose track."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pipeline.calibrate import speed_mps
from pipeline.exercises.base import (
    Penalty,
    RepMetrics,
    Rule,
    evaluate_rule,
    landmarks_are_visible,
    visible_coverage,
)
from pipeline.pose import PoseTrack
from pipeline.reps import Rep, rep_tempo_s, split_reps
from pipeline.smooth import joint_angle_deg, to_pixels

# thresholds for grading one push-up rep
MIN_ELBOW_PROMINENCE_DEG = 20.0
MIN_REP_DURATION_S = 0.8
MAX_ELBOW_DEPTH_DEG = 100.0  # bottom elbow angle must close to at most this
MAX_BODY_LINE_DEVIATION_DEG = 10.0
MIN_LOCKOUT_ELBOW_DEG = 155.0  # 5 deg slack for landmark noise
MIN_REP_TEMPO_S = 1.0

# point penalties for each failed rule
BASE_SCORE = 100
DEPTH_PENALTY = 25
BODY_LINE_PENALTY = 20
LOCKOUT_PENALTY = 20
TEMPO_PENALTY = 10

RULES: tuple[Rule, ...] = (
    Rule(
        name="elbow_depth",
        metric_key="elbow_depth_deg",
        comparison="max",
        target=MAX_ELBOW_DEPTH_DEG,
        unit="deg",
        penalty=DEPTH_PENALTY,
        cue="lower your chest until your elbows close further",
    ),
    Rule(
        name="body_line",
        metric_key="body_line_deg",
        comparison="max",
        target=MAX_BODY_LINE_DEVIATION_DEG,
        unit="deg",
        penalty=BODY_LINE_PENALTY,
        cue="brace your core so hips stay in line with shoulders and ankles",
    ),
    Rule(
        name="lockout",
        metric_key="lockout_deg",
        comparison="min",
        target=MIN_LOCKOUT_ELBOW_DEG,
        unit="deg",
        penalty=LOCKOUT_PENALTY,
        cue="press all the way up until your elbows are straight",
    ),
    Rule(
        name="tempo",
        metric_key="tempo_s",
        comparison="min",
        target=MIN_REP_TEMPO_S,
        unit="s",
        penalty=TEMPO_PENALTY,
        cue="slow the rep down and control both phases",
    ),
)


@dataclass(frozen=True)
class _SideLandmarks:
    shoulder: int
    elbow: int
    wrist: int
    hip: int
    knee: int
    ankle: int

    @property
    def indices(self) -> tuple[int, ...]:
        return (self.shoulder, self.elbow, self.wrist, self.hip, self.knee, self.ankle)

    @property
    def arm_indices(self) -> tuple[int, int, int]:
        return (self.shoulder, self.elbow, self.wrist)


LEFT_SIDE = _SideLandmarks(shoulder=11, elbow=13, wrist=15, hip=23, knee=25, ankle=27)
RIGHT_SIDE = _SideLandmarks(shoulder=12, elbow=14, wrist=16, hip=24, knee=26, ankle=28)


class Pushup:
    """grades push-up reps from a side-view pose track."""

    name = "pushup"
    rules: tuple[Rule, ...] = RULES

    def signal(self, track: PoseTrack) -> NDArray[np.float64]:
        """per-frame elbow angle in degrees for the more visible side."""
        side = _more_visible_side(track)
        points_px = to_pixels(track)
        return joint_angle_deg(
            points_px[:, side.shoulder],
            points_px[:, side.elbow],
            points_px[:, side.wrist],
        )

    def analyze(self, track: PoseTrack, px_per_cm: float) -> list[RepMetrics]:
        """split the track into push-up reps and grade each one."""
        if not math.isfinite(px_per_cm) or px_per_cm <= 0:
            raise ValueError(f"px_per_cm must be positive, got {px_per_cm}")
        if track.points.shape[0] != track.timestamps_s.shape[0]:
            raise ValueError("timestamps_s length must match frame count")
        if track.points.shape[0] == 0:
            return []
        side = _more_visible_side(track)
        if not landmarks_are_visible(track, (side.shoulder, side.elbow, side.wrist)):
            raise ValueError(
                "pushup needs a side view with shoulders, elbows and wrists visible; "
                "could not track them in this video"
            )
        points_px = to_pixels(track)
        shoulder = points_px[:, side.shoulder]
        angles_deg = self.signal(track)
        reps = split_reps(
            angles_deg,
            track.timestamps_s,
            min_prominence=MIN_ELBOW_PROMINENCE_DEG,
            min_rep_duration_s=MIN_REP_DURATION_S,
            extreme="min",
        )
        if not reps:
            return []
        shoulder_speed_mps = _shoulder_speed_mps(shoulder, track.timestamps_s, px_per_cm)
        return [_grade_rep(rep, angles_deg, points_px, shoulder_speed_mps, side) for rep in reps]


def _more_visible_side(track: PoseTrack) -> _SideLandmarks:
    left_score = _side_score(track, LEFT_SIDE)
    right_score = _side_score(track, RIGHT_SIDE)
    if right_score > left_score:
        return RIGHT_SIDE
    return LEFT_SIDE


def _side_score(track: PoseTrack, side: _SideLandmarks) -> tuple[float, float]:
    coverage = visible_coverage(track, side.arm_indices)
    values = track.visibility[:, side.indices]
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return coverage, 0.0
    return coverage, float(np.mean(finite))


def _shoulder_speed_mps(
    shoulder_px: NDArray[np.float64],
    timestamps_s: NDArray[np.float64],
    px_per_cm: float,
) -> NDArray[np.float64]:
    if shoulder_px.shape[0] < 2 or not np.any(np.isfinite(shoulder_px)):
        return np.full(shoulder_px.shape[0], np.nan, dtype=np.float64)
    return speed_mps(shoulder_px, timestamps_s, px_per_cm)


def _grade_rep(
    rep: Rep,
    angles_deg: NDArray[np.float64],
    points_px: NDArray[np.float64],
    shoulder_speed_mps: NDArray[np.float64],
    side: _SideLandmarks,
) -> RepMetrics:
    span_deg = angles_deg[rep.start_idx : rep.end_idx + 1]
    finite_span = span_deg[np.isfinite(span_deg)]
    elbow_depth_deg = float(np.min(finite_span)) if finite_span.size > 0 else math.nan
    lockout_deg = float(np.max(finite_span)) if finite_span.size > 0 else math.nan
    body_line_deg = _body_line_deviation_deg(points_px[rep.bottom_idx], side)
    descent_s, ascent_s = rep_tempo_s(rep)
    tempo_s = descent_s + ascent_s
    ascent_speed_mps = _mean_speed_mps(shoulder_speed_mps, rep.bottom_idx, rep.end_idx)

    values = {
        "elbow_depth_deg": elbow_depth_deg,
        "body_line_deg": body_line_deg,
        "lockout_deg": lockout_deg,
        "descent_s": descent_s,
        "ascent_s": ascent_s,
        "tempo_s": tempo_s,
        "ascent_speed_mps": ascent_speed_mps,
    }

    rules_by_metric = {rule.metric_key: rule for rule in RULES}
    issues: list[str] = []
    penalties: list[Penalty] = []
    depth_penalty = evaluate_rule(
        rules_by_metric["elbow_depth_deg"], elbow_depth_deg, missing_fails=True
    )
    if depth_penalty is not None:
        issues.append("elbow depth too shallow")
        penalties.append(depth_penalty)
    body_penalty = evaluate_rule(rules_by_metric["body_line_deg"], abs(body_line_deg))
    if body_penalty is not None:
        # positive deviation means the hip sits below the shoulder-ankle line
        if body_line_deg > 0:
            issues.append("hip sag")
        else:
            issues.append("hip pike")
        penalties.append(body_penalty)
    lockout_penalty = evaluate_rule(rules_by_metric["lockout_deg"], lockout_deg, missing_fails=True)
    if lockout_penalty is not None:
        issues.append("incomplete lockout")
        penalties.append(lockout_penalty)
    tempo_penalty = evaluate_rule(rules_by_metric["tempo_s"], tempo_s)
    if tempo_penalty is not None:
        issues.append("tempo too fast")
        penalties.append(tempo_penalty)
    points_lost = sum(penalty.points_lost for penalty in penalties)
    score = max(0, min(100, BASE_SCORE - points_lost))
    return RepMetrics(rep=rep, values=values, issues=issues, score=score, penalties=penalties)


def _body_line_deviation_deg(frame_points_px: NDArray[np.float64], side: _SideLandmarks) -> float:
    """signed hip angle off the shoulder-ankle line; positive means hip sag."""
    shoulder = frame_points_px[side.shoulder]
    hip = frame_points_px[side.hip]
    ankle = frame_points_px[side.ankle]
    if not (
        np.all(np.isfinite(shoulder)) and np.all(np.isfinite(hip)) and np.all(np.isfinite(ankle))
    ):
        return math.nan
    line = ankle - shoulder
    hip_vector = hip - shoulder
    line_length = float(np.hypot(line[0], line[1]))
    if line_length == 0.0:
        return math.nan
    cross = float(line[0] * hip_vector[1] - line[1] * hip_vector[0])
    dot = float(line[0] * hip_vector[0] + line[1] * hip_vector[1])
    return float(math.degrees(math.atan2(cross, dot)))


def _mean_speed_mps(speeds_mps: NDArray[np.float64], start_idx: int, end_idx: int) -> float:
    window = speeds_mps[start_idx : end_idx + 1]
    finite = window[np.isfinite(window)]
    if finite.size == 0:
        return math.nan
    return float(np.mean(finite))

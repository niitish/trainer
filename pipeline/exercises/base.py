"""interface every exercise module implements."""

import math
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from pipeline.pose import PoseTrack
from pipeline.reps import Rep

MIN_VISIBLE_FRAME_COVERAGE = 0.5
MIN_LANDMARK_VISIBILITY = 0.5

Comparison = Literal["min", "max"]


@dataclass(frozen=True)
class Rule:
    """one scoring rule: measured metric must respect a target threshold."""

    name: str
    metric_key: str
    comparison: Comparison
    target: float
    unit: str
    penalty: int
    cue: str


@dataclass(frozen=True)
class Penalty:
    """one failed rule recorded against a rep."""

    rule_name: str
    points_lost: int
    measured: float | None
    target: float


@dataclass(frozen=True)
class RepMetrics:
    """measured values and rule verdicts for one rep."""

    rep: Rep
    values: dict[str, float]  # named measurements, units in key suffix (_deg, _cm, _s, _mps)
    issues: list[str] = field(default_factory=list)  # short human readable form faults
    score: int = 100  # 0-100 from the rules, before llm grading
    penalties: list[Penalty] = field(default_factory=list)  # failed rules behind the score


class Exercise(Protocol):
    name: str
    rules: tuple[Rule, ...]

    def analyze(self, track: PoseTrack, px_per_cm: float) -> list[RepMetrics]:
        """split the (already smoothed) track into reps and measure each one."""
        ...

    def signal(self, track: PoseTrack) -> NDArray[np.float64]:
        """return the primary per-frame angle series used to split reps."""
        ...


def evaluate_rule(rule: Rule, measured: float, *, missing_fails: bool = False) -> Penalty | None:
    """return a penalty when a measured value breaks the rule target, else none."""
    if not math.isfinite(measured):
        if not missing_fails:
            return None
        return Penalty(
            rule_name=rule.name,
            points_lost=rule.penalty,
            measured=None,
            target=float(rule.target),
        )
    is_failed = measured > rule.target if rule.comparison == "max" else measured < rule.target
    if not is_failed:
        return None
    return Penalty(
        rule_name=rule.name,
        points_lost=rule.penalty,
        measured=float(measured),
        target=float(rule.target),
    )


def visible_coverage(
    track: PoseTrack,
    indices: tuple[int, ...],
    *,
    min_visibility: float = MIN_LANDMARK_VISIBILITY,
) -> float:
    """fraction of frames where every required landmark has finite visible coordinates."""
    frame_count = int(track.timestamps_s.shape[0])
    if frame_count == 0 or not indices:
        return 0.0
    columns = list(indices)
    finite = np.all(np.isfinite(track.points[:, columns, :]), axis=(1, 2))
    visibility = track.visibility[:, columns]
    visible = np.all(np.isfinite(visibility) & (visibility >= min_visibility), axis=1)
    return float(np.mean(finite & visible))


def landmarks_are_visible(
    track: PoseTrack,
    indices: tuple[int, ...],
    *,
    min_coverage: float = MIN_VISIBLE_FRAME_COVERAGE,
    min_visibility: float = MIN_LANDMARK_VISIBILITY,
) -> bool:
    """return true when enough frames track every required landmark visibly."""
    return visible_coverage(track, indices, min_visibility=min_visibility) >= min_coverage

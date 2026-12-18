"""interface every exercise module implements."""

from dataclasses import dataclass, field
from typing import Protocol

from pipeline.pose import PoseTrack
from pipeline.reps import Rep


@dataclass(frozen=True)
class RepMetrics:
    """measured values and rule verdicts for one rep."""

    rep: Rep
    values: dict[str, float]  # named measurements, units in key suffix (_deg, _cm, _s, _mps)
    issues: list[str] = field(default_factory=list)  # short human readable form faults
    score: int = 100  # 0-100 from the rules, before llm grading


class Exercise(Protocol):
    name: str

    def analyze(self, track: PoseTrack, px_per_cm: float) -> list[RepMetrics]:
        """split the (already smoothed) track into reps and measure each one."""
        ...

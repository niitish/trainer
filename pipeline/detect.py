"""exercise detection from a smoothed pose track."""

from dataclasses import dataclass, field

import httpx2

from pipeline.pose import PoseTrack


@dataclass(frozen=True)
class Detection:
    """which exercise a clip shows and how sure we are."""

    name: str  # one of pipeline.exercises.EXERCISE_NAMES
    confidence: float  # 0..1, margin between best and second-best exercise
    features: dict[str, float] = field(default_factory=dict)  # numbers the decision used


class DetectionError(ValueError):
    """raised when the exercise cannot be determined."""


def detect_exercise(track: PoseTrack) -> Detection:
    """rules-only detection; raises DetectionError when there is no usable motion."""
    raise NotImplementedError


def detect_with_llm_fallback(
    track: PoseTrack,
    *,
    api_key: str | None,
    base_url: str,
    model: str,
    client: httpx2.Client | None = None,
    min_confidence: float = 0.6,
) -> Detection:
    """rules first; below min_confidence ask the llm with feature numbers only."""
    raise NotImplementedError

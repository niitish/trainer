"""exercise detection from a smoothed pose track."""

import json
import logging
import math
import uuid
from dataclasses import dataclass, field

import httpx2
import numpy as np
from numpy.typing import NDArray

from pipeline.exercises import EXERCISE_NAMES
from pipeline.grading import REQUEST_TIMEOUT_S, USER_AGENT
from pipeline.pose import PoseTrack
from pipeline.smooth import joint_angle_deg, to_pixels

logger = logging.getLogger(__name__)

DETECTION_ERROR_PREFIX = "could not tell which exercise this is"

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

MAX_MISSING_FRACTION = 0.6
MIN_RANGE_SAMPLES = 3
PERCENTILE_LOW = 5.0
PERCENTILE_HIGH = 95.0
MIN_MOTION_ANGLE_RANGE_DEG = 10.0
MIN_MOTION_HIP_RANGE_REL = 0.1

# a wrist counts as above the shoulder only when clearly above it, not at shoulder height
ABOVE_SHOULDER_MARGIN_TORSO = 0.15
HORIZONTAL_FULL_DEG = 35.0
HORIZONTAL_NONE_DEG = 50.0
UPRIGHT_FULL_DEG = 70.0
UPRIGHT_NONE_DEG = 45.0
HANDS_ABOVE_LOW_FRACTION = 0.25
HANDS_ABOVE_HIGH_FRACTION = 0.5
ELBOW_FULL_RANGE_DEG = 80.0
KNEE_FULL_RANGE_DEG = 45.0
HIP_FULL_RANGE_REL = 0.5

DETECTION_PROMPT = (
    "you classify one workout clip from pose feature numbers. "
    "only use the numbers given; never invent measurements. "
    "return json only, with no markdown or extra text, in the shape "
    '{"exercise": "squat" | "pushup" | "pullup" | "none"}. '
    "use none when the numbers do not clearly match a squat, push-up or pull-up."
)


@dataclass(frozen=True)
class Detection:
    """which exercise a clip shows and how sure we are."""

    name: str  # one of pipeline.exercises.EXERCISE_NAMES
    confidence: float  # 0..1, margin between best and second-best exercise
    features: dict[str, float] = field(default_factory=dict)  # numbers the decision used


class DetectionError(ValueError):
    """raised when the exercise cannot be determined."""


def _finite_values(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """drop non-finite samples from a one-dimensional series."""
    return values[np.isfinite(values)]


def _finite_median(values: NDArray[np.float64], default: float = 0.0) -> float:
    """median of finite samples, or the default when none exist."""
    finite = _finite_values(values)
    if finite.size == 0:
        return default
    return float(np.median(finite))


def _mean_finite(values: NDArray[np.float64]) -> float:
    """mean of finite samples, or zero when none exist."""
    finite = _finite_values(values)
    if finite.size == 0:
        return 0.0
    return float(np.mean(finite))


def _robust_range(values: NDArray[np.float64]) -> float:
    """percentile spread of finite samples, or zero when too few exist."""
    finite = _finite_values(values)
    if finite.size < MIN_RANGE_SAMPLES:
        return 0.0
    low = float(np.percentile(finite, PERCENTILE_LOW))
    high = float(np.percentile(finite, PERCENTILE_HIGH))
    return high - low


def _clamp01(value: float) -> float:
    """clamp a number into the 0..1 range."""
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))


def _higher_is_better(value: float, none_value: float, full_value: float) -> float:
    """normalize a feature that reaches full score at a high value."""
    if full_value == none_value:
        return 1.0 if value >= full_value else 0.0
    return _clamp01((value - none_value) / (full_value - none_value))


def _lower_is_better(value: float, full_value: float, none_value: float) -> float:
    """normalize a feature that reaches full score at a low value."""
    if full_value == none_value:
        return 1.0 if value <= full_value else 0.0
    return _clamp01((none_value - value) / (none_value - full_value))


def _torso_side(
    visibility: NDArray[np.float64],
) -> tuple[int, int]:
    """pick the shoulder-hip pair on the more visible side."""
    left_visible = _mean_finite(visibility[:, [LEFT_SHOULDER, LEFT_HIP]])
    right_visible = _mean_finite(visibility[:, [RIGHT_SHOULDER, RIGHT_HIP]])
    if left_visible >= right_visible:
        return LEFT_SHOULDER, LEFT_HIP
    return RIGHT_SHOULDER, RIGHT_HIP


def _pick_joint_series(
    left_angles: NDArray[np.float64],
    right_angles: NDArray[np.float64],
    left_visibility: NDArray[np.float64],
    right_visibility: NDArray[np.float64],
) -> NDArray[np.float64]:
    """pick the joint-angle series with more finite samples, preferring visibility."""
    left_count = int(np.isfinite(left_angles).sum())
    right_count = int(np.isfinite(right_angles).sum())
    if left_count > right_count:
        return left_angles
    if right_count > left_count:
        return right_angles
    if _mean_finite(left_visibility) >= _mean_finite(right_visibility):
        return left_angles
    return right_angles


def _wrist_above_masks(
    points_px: NDArray[np.float64],
    margin_px: float,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """per-frame masks saying which side is measurable and which wrist is above the shoulder."""
    left_shoulder_y = points_px[:, LEFT_SHOULDER, 1]
    left_wrist_y = points_px[:, LEFT_WRIST, 1]
    right_shoulder_y = points_px[:, RIGHT_SHOULDER, 1]
    right_wrist_y = points_px[:, RIGHT_WRIST, 1]
    left_valid = np.isfinite(left_shoulder_y) & np.isfinite(left_wrist_y)
    right_valid = np.isfinite(right_shoulder_y) & np.isfinite(right_wrist_y)
    left_above = left_valid & (left_wrist_y < left_shoulder_y - margin_px)
    right_above = right_valid & (right_wrist_y < right_shoulder_y - margin_px)
    return left_valid, right_valid, left_above, right_above


def _hip_vertical_positions(points_px: NDArray[np.float64]) -> NDArray[np.float64]:
    """per-frame hip height in pixels, using one or both visible hips."""
    left_y = points_px[:, LEFT_HIP, 1]
    right_y = points_px[:, RIGHT_HIP, 1]
    both = np.isfinite(left_y) & np.isfinite(right_y)
    only_left = np.isfinite(left_y) & ~np.isfinite(right_y)
    positions: NDArray[np.float64] = np.where(
        both,
        (left_y + right_y) / 2.0,
        np.where(only_left, left_y, right_y),
    )
    positions[~np.isfinite(left_y) & ~np.isfinite(right_y)] = np.nan
    return positions


def _compute_features(track: PoseTrack) -> dict[str, float]:
    """compute interpretable motion and posture features from pixel landmarks."""
    points = np.asarray(track.points, dtype=np.float64)
    if points.shape[0] == 0:
        raise DetectionError(f"{DETECTION_ERROR_PREFIX}: the pose track has no frames")
    missing_fraction = float(np.mean(~np.isfinite(points)))
    if missing_fraction > MAX_MISSING_FRACTION:
        raise DetectionError(
            f"{DETECTION_ERROR_PREFIX}: {missing_fraction:.0%} of landmarks are missing, "
            "the clip does not show a usable pose"
        )

    points_px = to_pixels(track)
    visibility = np.asarray(track.visibility, dtype=np.float64)

    shoulder_index, hip_index = _torso_side(visibility)
    shoulder = points_px[:, shoulder_index]
    hip = points_px[:, hip_index]
    torso_dx = shoulder[:, 0] - hip[:, 0]
    torso_dy = shoulder[:, 1] - hip[:, 1]
    torso_angle_arr = np.degrees(np.arctan2(np.abs(torso_dy), np.abs(torso_dx)))
    torso_length_arr = np.hypot(torso_dx, torso_dy)
    valid_torso = (
        np.isfinite(torso_angle_arr) & np.isfinite(torso_length_arr) & (torso_length_arr > 0)
    )
    if not np.any(valid_torso):
        raise DetectionError(
            f"{DETECTION_ERROR_PREFIX}: shoulders and hips are not visible enough "
            "to measure the torso"
        )
    torso_angle_deg = float(np.median(torso_angle_arr[valid_torso]))
    torso_length_px = float(np.median(torso_length_arr[valid_torso]))

    left_valid, right_valid, left_above, right_above = _wrist_above_masks(
        points_px,
        ABOVE_SHOULDER_MARGIN_TORSO * torso_length_px,
    )
    usable_wrist_frames = left_valid | right_valid
    if np.any(usable_wrist_frames):
        wrists_above = (left_above | right_above) & usable_wrist_frames
        wrists_above_fraction = float(np.sum(wrists_above) / np.sum(usable_wrist_frames))
    else:
        wrists_above_fraction = 0.0

    left_knee_angles = joint_angle_deg(
        points_px[:, LEFT_HIP], points_px[:, LEFT_KNEE], points_px[:, LEFT_ANKLE]
    )
    right_knee_angles = joint_angle_deg(
        points_px[:, RIGHT_HIP], points_px[:, RIGHT_KNEE], points_px[:, RIGHT_ANKLE]
    )
    knee_angles = _pick_joint_series(
        left_knee_angles,
        right_knee_angles,
        visibility[:, [LEFT_HIP, LEFT_KNEE, LEFT_ANKLE]].mean(axis=1),
        visibility[:, [RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE]].mean(axis=1),
    )
    knee_angle_range_deg = _robust_range(knee_angles)

    left_elbow_angles = joint_angle_deg(
        points_px[:, LEFT_SHOULDER], points_px[:, LEFT_ELBOW], points_px[:, LEFT_WRIST]
    )
    right_elbow_angles = joint_angle_deg(
        points_px[:, RIGHT_SHOULDER], points_px[:, RIGHT_ELBOW], points_px[:, RIGHT_WRIST]
    )
    elbow_angles = _pick_joint_series(
        left_elbow_angles,
        right_elbow_angles,
        visibility[:, [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST]].mean(axis=1),
        visibility[:, [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST]].mean(axis=1),
    )
    elbow_angle_range_deg = _robust_range(elbow_angles)

    hip_positions = _hip_vertical_positions(points_px)
    hip_vertical_range_px = _robust_range(hip_positions)
    hip_vertical_range_rel = hip_vertical_range_px / torso_length_px

    return {
        "torso_angle_deg": float(torso_angle_deg),
        "wrists_above_shoulders_fraction": float(wrists_above_fraction),
        "knee_angle_range_deg": float(knee_angle_range_deg),
        "elbow_angle_range_deg": float(elbow_angle_range_deg),
        "hip_vertical_range_rel": float(hip_vertical_range_rel),
    }


def _score_exercises(features: dict[str, float]) -> dict[str, float]:
    """score each known exercise with interpretable rule weights in 0..1."""
    horizontal = _lower_is_better(
        features["torso_angle_deg"], HORIZONTAL_FULL_DEG, HORIZONTAL_NONE_DEG
    )
    upright = _higher_is_better(features["torso_angle_deg"], UPRIGHT_NONE_DEG, UPRIGHT_FULL_DEG)
    hands_above = _higher_is_better(
        features["wrists_above_shoulders_fraction"],
        HANDS_ABOVE_LOW_FRACTION,
        HANDS_ABOVE_HIGH_FRACTION,
    )
    hands_not_above = 1.0 - hands_above
    elbow_cycle = _clamp01(features["elbow_angle_range_deg"] / ELBOW_FULL_RANGE_DEG)
    knee_cycle = _clamp01(features["knee_angle_range_deg"] / KNEE_FULL_RANGE_DEG)
    hip_cycle = _clamp01(features["hip_vertical_range_rel"] / HIP_FULL_RANGE_REL)
    # hip travel stands in for knee travel when ankles are out of frame or hidden
    leg_cycle = max(knee_cycle, hip_cycle)
    return {
        "squat": upright * hands_not_above * leg_cycle,
        "pushup": horizontal * elbow_cycle,
        "pullup": hands_above * elbow_cycle,
    }


def detect_exercise(track: PoseTrack) -> Detection:
    """rules-only detection; raises DetectionError when there is no usable motion."""
    features = _compute_features(track)
    has_joint_motion = (
        max(features["knee_angle_range_deg"], features["elbow_angle_range_deg"])
        >= MIN_MOTION_ANGLE_RANGE_DEG
    )
    has_hip_motion = features["hip_vertical_range_rel"] >= MIN_MOTION_HIP_RANGE_REL
    if not has_joint_motion and not has_hip_motion:
        raise DetectionError(
            f"{DETECTION_ERROR_PREFIX}: the person barely moves "
            f"(knee {features['knee_angle_range_deg']:.1f} deg, "
            f"elbow {features['elbow_angle_range_deg']:.1f} deg, "
            f"hip {features['hip_vertical_range_rel']:.2f} torso lengths)"
        )

    scores = _score_exercises(features)
    unknown = sorted(set(scores) - set(EXERCISE_NAMES))
    if unknown:
        raise DetectionError(
            f"{DETECTION_ERROR_PREFIX}: detection rules reference unknown exercises "
            f"{', '.join(unknown)}"
        )
    ranked_names = sorted(
        (name for name in EXERCISE_NAMES if name in scores),
        key=lambda name: (-scores[name], name),
    )
    if not ranked_names:
        raise DetectionError(f"{DETECTION_ERROR_PREFIX}: no exercise rules are available")
    best_name = ranked_names[0]
    best_score = scores[best_name]
    second_score = scores[ranked_names[1]] if len(ranked_names) > 1 else 0.0
    confidence = _clamp01(best_score - second_score)
    return Detection(name=best_name, confidence=confidence, features=features)


def _extract_content(response: httpx2.Response) -> str:
    """pull the assistant message content out of a chat completions response."""
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("response body is not json") from exc
    if not isinstance(payload, dict):
        raise ValueError("response body is not a json object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("response has no choices")
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise ValueError("response choice is not an object")
    message = first_choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("response choice has no message")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("response message content is not text")
    return content


def _strip_code_fences(text: str) -> str:
    """remove a wrapping markdown code fence from model output."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_exercise_choice(content: str) -> str:
    """parse and validate the exercise name returned by the llm."""
    cleaned = _strip_code_fences(content)
    try:
        payload: object = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid json: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError("response is not a json object")
    raw_name = payload.get("exercise")
    if not isinstance(raw_name, str):
        raise ValueError("response exercise must be a string")
    name = raw_name.strip().lower()
    allowed = (*EXERCISE_NAMES, "none")
    if name not in allowed:
        raise ValueError(f"response exercise {raw_name!r} is not one of {', '.join(allowed)}")
    return name


def _request_exercise_from_llm(
    features: dict[str, float],
    *,
    api_key: str,
    base_url: str,
    model: str,
    client: httpx2.Client | None,
) -> str:
    """send only feature numbers to the chat completions endpoint and parse its choice."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    body: dict[str, object] = {
        "model": model,
        "messages": [
            {"role": "system", "content": DETECTION_PROMPT},
            {
                "role": "user",
                "content": json.dumps(features, sort_keys=True),
            },
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        "x-opencode-session": uuid.uuid4().hex,
    }

    def send(http_client: httpx2.Client) -> str:
        try:
            response = http_client.post(url, headers=headers, json=body)
            response.raise_for_status()
        except httpx2.HTTPStatusError as exc:
            status = exc.response.status_code
            raise DetectionError(
                f"{DETECTION_ERROR_PREFIX}: detection endpoint returned http {status}; "
                f"check model {model!r} and endpoint {url!r}, or use a clip one exercise "
                "clearly dominates"
            ) from exc
        except httpx2.HTTPError as exc:
            raise DetectionError(
                f"{DETECTION_ERROR_PREFIX}: could not reach detection endpoint {url!r}: "
                f"{type(exc).__name__}; check the base url and network"
            ) from exc
        try:
            content = _extract_content(response)
            return _parse_exercise_choice(content)
        except ValueError as exc:
            raise DetectionError(
                f"{DETECTION_ERROR_PREFIX}: detection model {model!r} returned invalid "
                f"output ({exc}); check that the model supports json response_format"
            ) from exc

    if client is not None:
        return send(client)
    timeout = httpx2.Timeout(REQUEST_TIMEOUT_S)
    with httpx2.Client(timeout=timeout) as owned_client:
        return send(owned_client)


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
    detection = detect_exercise(track)
    if detection.confidence >= min_confidence:
        return detection
    if not api_key:
        raise DetectionError(
            f"{DETECTION_ERROR_PREFIX}: rules confidence {detection.confidence:.2f} is "
            f"below {min_confidence:.2f} and no api key is configured; pass an api key "
            "or use a clip where one exercise clearly dominates"
        )
    name = _request_exercise_from_llm(
        detection.features,
        api_key=api_key,
        base_url=base_url,
        model=model,
        client=client,
    )
    if name == "none":
        raise DetectionError(
            f"{DETECTION_ERROR_PREFIX}: the detection model reported none of the "
            "supported exercises; record a clip clearly showing a squat, push-up or pull-up"
        )
    # the llm returns a category, not a score margin, so a validated answer is full confidence
    return Detection(name=name, confidence=1.0, features=detection.features)

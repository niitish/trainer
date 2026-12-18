"""exercise detection from a smoothed pose track using the llm."""

import json
import logging
import math
import uuid
from dataclasses import dataclass
from typing import Literal

import httpx2
from pydantic import BaseModel, Field, ValidationError, field_validator

from pipeline.grading import REQUEST_TIMEOUT_S, USER_AGENT
from pipeline.pose import LANDMARK_COUNT, PoseTrack

logger = logging.getLogger(__name__)

DETECTION_ERROR_PREFIX = "could not tell which exercise this is"

TARGET_SAMPLE_FPS = 3.0
MAX_SAMPLED_FRAMES = 40

# mediapipe pose landmark names in index order
LANDMARK_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

SYSTEM_PROMPT = (
    "you are given raw mediapipe pose landmarks over time for one workout clip. "
    "coordinates are normalized image x (right) and y (which grows downward, so a smaller y "
    "is higher), plus a visibility per landmark; landmark_names lists the name of each "
    "landmark index. decide whether the clip shows a squat, pushup or pullup, or none, "
    "reasoning from the motion of the joints across frames rather than a single frame. "
    "return json only, with no markdown or extra text, in the shape "
    '{"exercise": "squat" | "pushup" | "pullup" | "none", '
    '"confidence": 0..1, "reason": "one short sentence"}. '
    "use none when the motion does not clearly show one of the three exercises."
)


@dataclass(frozen=True)
class Detection:
    """which exercise a clip shows, the model confidence and a short reason."""

    name: str  # one of pipeline.exercises.EXERCISE_NAMES
    confidence: float  # 0..1, confidence reported by the model
    reason: str  # one short sentence from the model explaining the choice


class DetectionError(ValueError):
    """raised when the exercise cannot be determined."""


class _DetectionAnswer(BaseModel):
    """validated json answer from the exercise detection model."""

    exercise: Literal["squat", "pushup", "pullup", "none"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str

    @field_validator("exercise", mode="before")
    @classmethod
    def _normalize_exercise(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("confidence")
    @classmethod
    def _finite_confidence(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("confidence must be finite")
        return value

    @field_validator("reason")
    @classmethod
    def _strip_reason(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("reason must not be empty")
        return stripped


def _round_or_none(value: float, digits: int) -> float | None:
    """round a finite number or return none for missing landmarks."""
    if not math.isfinite(value):
        return None
    return round(float(value), digits)


def _sample_frame_indices(frame_count: int, fps: float) -> list[int]:
    """pick evenly spaced frame indices at about target fps capped at max frames."""
    if frame_count <= 0:
        return []
    if not math.isfinite(fps) or fps <= 0.0:
        count = min(frame_count, MAX_SAMPLED_FRAMES)
    else:
        duration_s = frame_count / fps
        desired = max(1, math.ceil(duration_s * TARGET_SAMPLE_FPS))
        count = min(frame_count, MAX_SAMPLED_FRAMES, desired)
    if count >= frame_count:
        return list(range(frame_count))
    if count == 1:
        return [0]
    step = (frame_count - 1) / (count - 1)
    return [round(index * step) for index in range(count)]


def _build_payload(track: PoseTrack) -> dict[str, object]:
    """build the compact landmark payload sent to the detection llm."""
    frame_count = int(track.points.shape[0])
    if frame_count == 0:
        raise DetectionError(f"{DETECTION_ERROR_PREFIX}: the pose track has no frames")
    fps = float(track.fps)
    duration_s = frame_count / fps if math.isfinite(fps) and fps > 0.0 else 0.0
    frames: list[dict[str, object]] = []
    for frame_index in _sample_frame_indices(frame_count, fps):
        landmarks: list[list[float | None]] = []
        for landmark_index in range(LANDMARK_COUNT):
            landmarks.append(
                [
                    _round_or_none(
                        float(track.points[frame_index, landmark_index, 0]),
                        2,
                    ),
                    _round_or_none(
                        float(track.points[frame_index, landmark_index, 1]),
                        2,
                    ),
                    _round_or_none(
                        float(track.visibility[frame_index, landmark_index]),
                        1,
                    ),
                ]
            )
        frames.append(
            {
                "time_s": _round_or_none(float(track.timestamps_s[frame_index]), 2),
                "landmarks": landmarks,
            }
        )
    return {
        "width_px": int(track.width_px),
        "height_px": int(track.height_px),
        "fps": _round_or_none(fps, 2),
        "duration_s": _round_or_none(duration_s, 2),
        "landmark_names": list(LANDMARK_NAMES),
        "frames": frames,
    }


def _strip_code_fences(text: str) -> str:
    """remove a wrapping markdown code fence from model output."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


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


def _parse_answer(content: str) -> _DetectionAnswer:
    """parse model content into a validated detection answer."""
    cleaned = _strip_code_fences(content)
    try:
        data: object = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid json: {exc.msg}") from exc
    try:
        return _DetectionAnswer.model_validate(data)
    except ValidationError as exc:
        error = exc.errors()[0]
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        raise ValueError(f"schema mismatch at {location}: {error['msg']}") from exc


def _request_answer(
    client: httpx2.Client,
    url: str,
    api_key: str,
    model: str,
    payload: dict[str, object],
    session_id: str,
) -> _DetectionAnswer:
    """send the landmark payload and parse the model answer."""
    body: dict[str, object] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(payload, sort_keys=True, allow_nan=False),
            },
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        "x-opencode-session": session_id,
    }
    try:
        response = client.post(url, headers=headers, json=body)
        response.raise_for_status()
    except httpx2.HTTPStatusError as exc:
        status = exc.response.status_code
        raise DetectionError(
            f"{DETECTION_ERROR_PREFIX}: detection endpoint returned http {status}; "
            f"check model {model!r} and endpoint {url!r}, or pass --exercise"
        ) from exc
    except httpx2.HTTPError as exc:
        raise DetectionError(
            f"{DETECTION_ERROR_PREFIX}: could not reach detection endpoint {url!r}: "
            f"{type(exc).__name__}; check the network or pass --exercise"
        ) from exc
    content = _extract_content(response)
    return _parse_answer(content)


def _detect_with_client(
    client: httpx2.Client,
    url: str,
    api_key: str,
    model: str,
    payload: dict[str, object],
    session_id: str,
) -> Detection:
    """attempt detection twice when the model output is invalid."""
    attempts = 2
    last_error = "unknown error"
    for attempt in range(1, attempts + 1):
        try:
            answer = _request_answer(client, url, api_key, model, payload, session_id)
        except DetectionError:
            raise
        except ValueError as exc:
            last_error = str(exc)
            logger.warning(
                "detection attempt %d/%d returned invalid output: %s",
                attempt,
                attempts,
                last_error,
            )
            continue
        if answer.exercise == "none":
            raise DetectionError(
                f"{DETECTION_ERROR_PREFIX}: the detection model reported none of the "
                "supported exercises; record a clip clearly showing a squat, push-up or "
                "pull-up, or pass --exercise"
            )
        return Detection(
            name=answer.exercise,
            confidence=float(answer.confidence),
            reason=answer.reason,
        )
    raise DetectionError(
        f"{DETECTION_ERROR_PREFIX}: detection model {model!r} returned invalid output after "
        f"{attempts} attempts: {last_error}; check that the model supports json "
        "response_format, or pass --exercise"
    )


def detect_exercise(
    track: PoseTrack,
    *,
    api_key: str | None,
    base_url: str,
    model: str,
    client: httpx2.Client | None = None,
) -> Detection:
    """ask the configured llm which exercise a clip shows from its pose landmarks."""
    if api_key is None or not api_key.strip():
        raise DetectionError(
            f"{DETECTION_ERROR_PREFIX}: no detection api key configured; "
            "set OPENCODE_API_KEY or pass --exercise"
        )
    payload = _build_payload(track)
    url = f"{base_url.rstrip('/')}/chat/completions"
    session_id = uuid.uuid4().hex
    if client is not None:
        return _detect_with_client(client, url, api_key, model, payload, session_id)
    timeout = httpx2.Timeout(REQUEST_TIMEOUT_S)
    with httpx2.Client(timeout=timeout) as owned_client:
        return _detect_with_client(owned_client, url, api_key, model, payload, session_id)

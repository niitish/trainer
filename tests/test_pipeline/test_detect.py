"""tests for exercise detection rules and the llm fallback."""

import json

import httpx2
import numpy as np
import pytest
from numpy.typing import NDArray

from pipeline.detect import (
    Detection,
    DetectionError,
    detect_exercise,
    detect_with_llm_fallback,
)
from pipeline.grading import USER_AGENT
from pipeline.pose import PoseTrack

FRAME_COUNT = 32
WIDTH_PX = 1000
HEIGHT_PX = 1000
FPS = 15.0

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


def _make_track(points: NDArray[np.float64]) -> PoseTrack:
    """build a pose track with every landmark visible."""
    frame_count = points.shape[0]
    return PoseTrack(
        fps=FPS,
        width_px=WIDTH_PX,
        height_px=HEIGHT_PX,
        timestamps_s=np.arange(frame_count, dtype=np.float64) / FPS,
        points=points,
        visibility=np.ones((frame_count, 33), dtype=np.float64),
    )


def _set_pair(
    points: NDArray[np.float64],
    frame: int,
    left_index: int,
    right_index: int,
    x: float,
    y: float,
) -> None:
    """place both left and right landmarks of a pair at the same point."""
    for index in (left_index, right_index):
        points[frame, index, 0] = x
        points[frame, index, 1] = y


def _squat_track() -> PoseTrack:
    """upright torso with cycling knees and arms hanging below the shoulders."""
    points = np.full((FRAME_COUNT, 33, 2), 0.5, dtype=np.float64)
    phases = np.linspace(0.0, 2.0 * np.pi, FRAME_COUNT, endpoint=False)
    for frame, phase in enumerate(phases):
        _set_pair(points, frame, LEFT_SHOULDER, RIGHT_SHOULDER, 0.5, 0.3)
        _set_pair(points, frame, LEFT_HIP, RIGHT_HIP, 0.5, 0.55)
        _set_pair(points, frame, LEFT_KNEE, RIGHT_KNEE, 0.5, 0.72)
        ankle_x = 0.5 + 0.28 * float(np.sin(phase))
        _set_pair(points, frame, LEFT_ANKLE, RIGHT_ANKLE, ankle_x, 0.9)
        _set_pair(points, frame, LEFT_ELBOW, RIGHT_ELBOW, 0.5, 0.45)
        _set_pair(points, frame, LEFT_WRIST, RIGHT_WRIST, 0.5, 0.6)
    return _make_track(points)


def _pushup_track() -> PoseTrack:
    """horizontal torso with cycling elbows and hands below the shoulders."""
    points = np.full((FRAME_COUNT, 33, 2), 0.5, dtype=np.float64)
    phases = np.linspace(0.0, 2.0 * np.pi, FRAME_COUNT, endpoint=False)
    for frame, phase in enumerate(phases):
        _set_pair(points, frame, LEFT_SHOULDER, RIGHT_SHOULDER, 0.3, 0.5)
        _set_pair(points, frame, LEFT_HIP, RIGHT_HIP, 0.6, 0.5)
        elbow_x = 0.3 + 0.15 * float(np.sin(phase))
        _set_pair(points, frame, LEFT_ELBOW, RIGHT_ELBOW, elbow_x, 0.625)
        _set_pair(points, frame, LEFT_WRIST, RIGHT_WRIST, 0.3, 0.75)
        _set_pair(points, frame, LEFT_KNEE, RIGHT_KNEE, 0.75, 0.55)
        _set_pair(points, frame, LEFT_ANKLE, RIGHT_ANKLE, 0.9, 0.6)
    return _make_track(points)


def _pullup_track() -> PoseTrack:
    """upright torso with wrists above the shoulders and cycling elbows."""
    points = np.full((FRAME_COUNT, 33, 2), 0.5, dtype=np.float64)
    phases = np.linspace(0.0, 2.0 * np.pi, FRAME_COUNT, endpoint=False)
    for frame, phase in enumerate(phases):
        _set_pair(points, frame, LEFT_SHOULDER, RIGHT_SHOULDER, 0.5, 0.35)
        _set_pair(points, frame, LEFT_HIP, RIGHT_HIP, 0.5, 0.65)
        elbow_x = 0.5 + 0.18 * float(np.sin(phase))
        _set_pair(points, frame, LEFT_ELBOW, RIGHT_ELBOW, elbow_x, 0.235)
        _set_pair(points, frame, LEFT_WRIST, RIGHT_WRIST, 0.5, 0.12)
        _set_pair(points, frame, LEFT_KNEE, RIGHT_KNEE, 0.5, 0.82)
        _set_pair(points, frame, LEFT_ANKLE, RIGHT_ANKLE, 0.5, 0.95)
    return _make_track(points)


def _ambiguous_track() -> PoseTrack:
    """upright torso with knees cycling and wrists above the shoulders in 3/8 frames."""
    points = np.full((FRAME_COUNT, 33, 2), 0.5, dtype=np.float64)
    phases = np.linspace(0.0, 2.0 * np.pi, FRAME_COUNT, endpoint=False)
    for frame, phase in enumerate(phases):
        _set_pair(points, frame, LEFT_SHOULDER, RIGHT_SHOULDER, 0.5, 0.3)
        _set_pair(points, frame, LEFT_HIP, RIGHT_HIP, 0.5, 0.55)
        _set_pair(points, frame, LEFT_KNEE, RIGHT_KNEE, 0.5, 0.72)
        ankle_x = 0.5 + 0.28 * float(np.sin(phase))
        _set_pair(points, frame, LEFT_ANKLE, RIGHT_ANKLE, ankle_x, 0.9)
        wrist_y = 0.15 if frame < 12 else 0.45
        elbow_x = 0.5 + 0.12 * float(np.sin(phase))
        elbow_y = (0.3 + wrist_y) / 2.0
        _set_pair(points, frame, LEFT_ELBOW, RIGHT_ELBOW, elbow_x, elbow_y)
        _set_pair(points, frame, LEFT_WRIST, RIGHT_WRIST, 0.5, wrist_y)
    return _make_track(points)


def _standing_still_track() -> PoseTrack:
    """standing pose whose joints never move."""
    points = np.full((FRAME_COUNT, 33, 2), 0.5, dtype=np.float64)
    for frame in range(FRAME_COUNT):
        _set_pair(points, frame, LEFT_SHOULDER, RIGHT_SHOULDER, 0.5, 0.3)
        _set_pair(points, frame, LEFT_HIP, RIGHT_HIP, 0.5, 0.55)
        _set_pair(points, frame, LEFT_KNEE, RIGHT_KNEE, 0.5, 0.72)
        _set_pair(points, frame, LEFT_ANKLE, RIGHT_ANKLE, 0.5, 0.9)
        _set_pair(points, frame, LEFT_ELBOW, RIGHT_ELBOW, 0.5, 0.45)
        _set_pair(points, frame, LEFT_WRIST, RIGHT_WRIST, 0.5, 0.6)
    return _make_track(points)


def _chat_response(content: str) -> httpx2.Response:
    """build a minimal chat completions response carrying content."""
    return httpx2.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_detects_synthetic_squat() -> None:
    detection = detect_exercise(_squat_track())

    assert detection.name == "squat"
    assert detection.confidence >= 0.6
    assert detection.features["torso_angle_deg"] >= 70.0
    assert detection.features["wrists_above_shoulders_fraction"] == 0.0
    assert detection.features["knee_angle_range_deg"] >= 45.0


def test_detects_synthetic_pushup() -> None:
    detection = detect_exercise(_pushup_track())

    assert detection.name == "pushup"
    assert detection.confidence >= 0.6
    assert detection.features["torso_angle_deg"] <= 35.0
    assert detection.features["elbow_angle_range_deg"] >= 80.0


def test_detects_synthetic_pullup() -> None:
    detection = detect_exercise(_pullup_track())

    assert detection.name == "pullup"
    assert detection.confidence >= 0.6
    assert detection.features["wrists_above_shoulders_fraction"] >= 0.5
    assert detection.features["elbow_angle_range_deg"] >= 80.0


def test_rejects_standing_still_track_as_no_motion() -> None:
    with pytest.raises(DetectionError, match="could not tell which exercise this is"):
        detect_exercise(_standing_still_track())


def test_rejects_track_with_too_many_missing_landmarks() -> None:
    points = np.full((20, 33, 2), np.nan, dtype=np.float64)
    points[0] = 0.5
    track = _make_track(points)

    with pytest.raises(DetectionError, match="could not tell which exercise this is"):
        detect_exercise(track)


def test_ambiguous_track_has_low_rules_confidence() -> None:
    detection = detect_exercise(_ambiguous_track())

    assert detection.confidence < 0.6


def test_llm_fallback_sends_only_feature_numbers_and_returns_choice() -> None:
    track = _ambiguous_track()
    rules = detect_exercise(track)
    captured: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return _chat_response(json.dumps({"exercise": "squat"}))

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        detection = detect_with_llm_fallback(
            track,
            api_key="secret-key",
            base_url="https://llm.example.test/v1/",
            model="test-model",
            client=client,
        )

    assert detection == Detection(
        name="squat",
        confidence=1.0,
        features=rules.features,
    )
    assert len(captured) == 1
    request = captured[0]
    assert request.method == "POST"
    assert str(request.url) == "https://llm.example.test/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret-key"
    assert request.headers["user-agent"] == USER_AGENT
    assert request.headers["x-opencode-session"]
    body: dict[str, object] = json.loads(request.content)
    assert body["model"] == "test-model"
    assert body["response_format"] == {"type": "json_object"}
    messages = body["messages"]
    assert isinstance(messages, list)
    assert messages[0]["role"] == "system"
    assert "json" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    sent = json.loads(messages[1]["content"])
    assert sent == rules.features
    assert set(sent) == {
        "torso_angle_deg",
        "wrists_above_shoulders_fraction",
        "knee_angle_range_deg",
        "elbow_angle_range_deg",
        "hip_vertical_range_rel",
    }


def test_llm_fallback_skips_request_when_rules_confident() -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return _chat_response(json.dumps({"exercise": "pushup"}))

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        detection = detect_with_llm_fallback(
            _squat_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert calls == 0
    assert detection.name == "squat"


def test_llm_fallback_accepts_fenced_json() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return _chat_response('```json\n{"exercise": "pullup"}\n```')

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        detection = detect_with_llm_fallback(
            _ambiguous_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert detection.name == "pullup"


def test_llm_fallback_raises_without_api_key() -> None:
    with pytest.raises(DetectionError, match="no api key"):
        detect_with_llm_fallback(
            _ambiguous_track(),
            api_key=None,
            base_url="https://llm.example.test/v1",
            model="test-model",
        )


def test_llm_fallback_raises_on_none_choice() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return _chat_response(json.dumps({"exercise": "none"}))

    with (
        httpx2.Client(transport=httpx2.MockTransport(handler)) as client,
        pytest.raises(DetectionError, match="reported none"),
    ):
        detect_with_llm_fallback(
            _ambiguous_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        json.dumps({"exercise": "burpee"}),
        json.dumps({"exercise": 3}),
        json.dumps([]),
    ],
)
def test_llm_fallback_raises_on_invalid_answer(content: str) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return _chat_response(content)

    with (
        httpx2.Client(transport=httpx2.MockTransport(handler)) as client,
        pytest.raises(DetectionError, match="returned invalid output"),
    ):
        detect_with_llm_fallback(
            _ambiguous_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )


def test_llm_fallback_raises_on_http_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, json={"error": "boom"})

    with (
        httpx2.Client(transport=httpx2.MockTransport(handler)) as client,
        pytest.raises(DetectionError, match="http 500"),
    ):
        detect_with_llm_fallback(
            _ambiguous_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

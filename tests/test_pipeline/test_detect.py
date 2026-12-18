"""tests for llm exercise detection from pose landmarks."""

import json
import logging
import math

import httpx2
import numpy as np
import pytest

from pipeline.detect import (
    LANDMARK_NAMES,
    Detection,
    DetectionError,
    detect_exercise,
)
from pipeline.grading import USER_AGENT
from pipeline.pose import LANDMARK_COUNT, PoseTrack

VALID_ANSWER = {
    "exercise": "squat",
    "confidence": 0.87,
    "reason": "hips drop and knees bend through every rep",
}


def _make_track(frame_count: int = 150, fps: float = 15.0) -> PoseTrack:
    """build a synthetic pose track with varied coordinates and one missing x."""
    points = np.full((frame_count, LANDMARK_COUNT, 2), 0.5, dtype=np.float64)
    visibility = np.ones((frame_count, LANDMARK_COUNT), dtype=np.float64)
    points[:, :, 0] = np.linspace(0.1, 0.9, frame_count, dtype=np.float64)[:, None]
    points[0, 0, 0] = math.nan
    points[0, 1, 0] = 0.123456
    points[0, 1, 1] = 0.987654
    visibility[0, 0] = 0.44
    visibility[0, 1] = 0.96
    timestamps_s = np.arange(frame_count, dtype=np.float64) / fps
    return PoseTrack(
        fps=fps,
        width_px=1280,
        height_px=720,
        timestamps_s=timestamps_s,
        points=points,
        visibility=visibility,
    )


def _chat_response(content: str) -> httpx2.Response:
    """build a minimal chat completions response carrying content."""
    return httpx2.Response(200, json={"choices": [{"message": {"content": content}}]})


def _user_payload(request: httpx2.Request) -> dict[str, object]:
    """extract the decoded user message payload from a chat completions request."""
    body: dict[str, object] = json.loads(request.content)
    messages = body["messages"]
    assert isinstance(messages, list)
    assert messages[1]["role"] == "user"
    payload: dict[str, object] = json.loads(messages[1]["content"])
    return payload


def test_detect_exercise_parses_answer_and_sends_expected_request() -> None:
    captured: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return _chat_response(json.dumps(VALID_ANSWER))

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        detection = detect_exercise(
            _make_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1/",
            model="test-model",
            client=client,
        )

    assert detection == Detection(
        name="squat",
        confidence=0.87,
        reason="hips drop and knees bend through every rep",
    )
    assert len(captured) == 1
    request = captured[0]
    assert request.method == "POST"
    assert str(request.url) == "https://llm.example.test/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret-key"
    assert request.headers["user-agent"] == USER_AGENT
    body: dict[str, object] = json.loads(request.content)
    assert body["model"] == "test-model"
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0
    messages = body["messages"]
    assert isinstance(messages, list)
    assert messages[0]["role"] == "system"
    system_prompt = messages[0]["content"]
    assert isinstance(system_prompt, str)
    assert "mediapipe pose landmarks" in system_prompt
    assert "y" in system_prompt and "downward" in system_prompt
    assert "squat" in system_prompt
    assert "pushup" in system_prompt
    assert "pullup" in system_prompt
    assert "none" in system_prompt
    assert "json only" in system_prompt
    assert "reason" in system_prompt


def test_detect_exercise_sets_session_header() -> None:
    captured: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return _chat_response(json.dumps(VALID_ANSWER))

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        detect_exercise(
            _make_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    session_id = captured[0].headers["x-opencode-session"]
    assert len(session_id) == 32
    assert all(character in "0123456789abcdef" for character in session_id)


def test_payload_contains_sampled_landmarks_and_is_bounded() -> None:
    captured: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return _chat_response(json.dumps(VALID_ANSWER))

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        detect_exercise(
            _make_track(frame_count=150, fps=15.0),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    payload = _user_payload(captured[0])
    assert payload["width_px"] == 1280
    assert payload["height_px"] == 720
    assert payload["fps"] == 15.0
    assert payload["duration_s"] == 10.0
    assert payload["landmark_names"] == list(LANDMARK_NAMES)
    assert len(LANDMARK_NAMES) == LANDMARK_COUNT
    assert LANDMARK_NAMES[0] == "nose"
    assert LANDMARK_NAMES[11] == "left_shoulder"
    assert LANDMARK_NAMES[23] == "left_hip"
    assert LANDMARK_NAMES[32] == "right_foot_index"

    frames = payload["frames"]
    assert isinstance(frames, list)
    # 10 s at about 3 fps samples 30 frames
    assert len(frames) == 30
    first_frame = frames[0]
    assert isinstance(first_frame, dict)
    assert first_frame["time_s"] == 0.0
    landmarks = first_frame["landmarks"]
    assert isinstance(landmarks, list)
    assert len(landmarks) == LANDMARK_COUNT
    assert landmarks[0] == [None, 0.5, 0.4]
    assert landmarks[1] == [0.12, 0.99, 1.0]
    assert len(landmarks[0]) == 3
    for frame in frames:
        assert isinstance(frame, dict)
        frame_landmarks = frame["landmarks"]
        assert isinstance(frame_landmarks, list)
        assert len(frame_landmarks) == LANDMARK_COUNT
        for landmark in frame_landmarks:
            assert isinstance(landmark, list)
            assert len(landmark) == 3

    user_content = json.loads(captured[0].content)["messages"][1]["content"]
    assert isinstance(user_content, str)
    assert "NaN" not in user_content
    assert len(user_content) < 30_000


def test_payload_caps_sampled_frames_for_long_tracks() -> None:
    captured: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return _chat_response(json.dumps(VALID_ANSWER))

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        detect_exercise(
            _make_track(frame_count=300, fps=15.0),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    payload = _user_payload(captured[0])
    frames = payload["frames"]
    assert isinstance(frames, list)
    assert len(frames) == 40
    user_content = json.loads(captured[0].content)["messages"][1]["content"]
    assert isinstance(user_content, str)
    assert len(user_content) < 30_000


def test_detect_exercise_raises_on_none_choice() -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return _chat_response(
            json.dumps(
                {
                    "exercise": "none",
                    "confidence": 0.2,
                    "reason": "the person is standing still",
                }
            )
        )

    with (
        httpx2.Client(transport=httpx2.MockTransport(handler)) as client,
        pytest.raises(DetectionError, match="none of the supported exercises"),
    ):
        detect_exercise(
            _make_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert calls == 1


def test_detect_exercise_retries_invalid_json_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured: list[httpx2.Request] = []
    answers = [
        "not json at all",
        "```json\n" + json.dumps(VALID_ANSWER) + "\n```",
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return _chat_response(answers[len(captured) - 1])

    with (
        caplog.at_level(logging.WARNING),
        httpx2.Client(transport=httpx2.MockTransport(handler)) as client,
    ):
        detection = detect_exercise(
            _make_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert detection.name == "squat"
    assert len(captured) == 2
    assert captured[0].headers["x-opencode-session"] == captured[1].headers["x-opencode-session"]
    assert "secret-key" not in caplog.text


def test_detect_exercise_raises_after_two_invalid_attempts() -> None:
    captured: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return _chat_response("not json")

    with (
        httpx2.Client(transport=httpx2.MockTransport(handler)) as client,
        pytest.raises(DetectionError, match="after 2 attempts"),
    ):
        detect_exercise(
            _make_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert len(captured) == 2


@pytest.mark.parametrize(
    "content",
    [
        json.dumps(
            {
                "exercise": "burpee",
                "confidence": 0.9,
                "reason": "jumping movement",
            }
        ),
        json.dumps({"exercise": "squat", "confidence": 1.5, "reason": "hips drop"}),
        json.dumps({"exercise": "squat", "confidence": 0.5, "reason": ""}),
        json.dumps({"exercise": "squat", "confidence": 0.5}),
        json.dumps([]),
    ],
)
def test_detect_exercise_rejects_invalid_answer(content: str) -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return _chat_response(content)

    with (
        httpx2.Client(transport=httpx2.MockTransport(handler)) as client,
        pytest.raises(DetectionError, match="returned invalid output after 2 attempts"),
    ):
        detect_exercise(
            _make_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert calls == 2


@pytest.mark.parametrize("api_key", [None, "", "   "])
def test_detect_exercise_raises_without_api_key(api_key: str | None) -> None:
    with pytest.raises(DetectionError) as error:
        detect_exercise(
            _make_track(),
            api_key=api_key,
            base_url="https://llm.example.test/v1",
            model="test-model",
        )

    message = str(error.value)
    assert "OPENCODE_API_KEY" in message
    assert "--exercise" in message


def test_detect_exercise_raises_on_http_error() -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(500, json={"error": "boom"})

    with (
        httpx2.Client(transport=httpx2.MockTransport(handler)) as client,
        pytest.raises(DetectionError, match="http 500"),
    ):
        detect_exercise(
            _make_track(),
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert calls == 1

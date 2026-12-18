"""tests for the llm grading client and deterministic fallback."""

import json
import logging

import httpx2
import pytest

from pipeline.grading import (
    GradingError,
    RepFeedback,
    SetGrade,
    fallback_grade,
    grade_set,
)

SAMPLE_METRICS: dict[str, object] = {
    "exercise": "squat",
    "rep_count": 2,
    "rep_scores": [80, 65],
}

VALID_GRADE_JSON = json.dumps(
    {
        "score": 78,
        "summary": "solid set",
        "strengths": ["good depth"],
        "issues": ["knees cave on rep 2"],
        "reps": [
            {"rep_index": 0, "score": 85, "issues": [], "timestamp_s": 1.5},
            {"rep_index": 1, "score": 70, "issues": ["knees cave"], "timestamp_s": 4.0},
        ],
    }
)


def _chat_response(content: str) -> httpx2.Response:
    """build a minimal chat completions response carrying content."""
    return httpx2.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_grade_set_sends_expected_request_and_parses_grade() -> None:
    captured: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return _chat_response(VALID_GRADE_JSON)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        grade = grade_set(
            SAMPLE_METRICS,
            api_key="secret-key",
            base_url="https://llm.example.test/v1/",
            model="test-model",
            client=client,
        )

    assert len(captured) == 1
    request = captured[0]
    assert request.method == "POST"
    assert str(request.url) == "https://llm.example.test/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer secret-key"
    body: dict[str, object] = json.loads(request.content)
    assert body["model"] == "test-model"
    assert body["response_format"] == {"type": "json_object"}
    messages = body["messages"]
    assert isinstance(messages, list)
    assert messages[0]["role"] == "system"
    assert "strict personal trainer" in messages[0]["content"]
    assert "only use the numbers" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert json.loads(messages[1]["content"]) == SAMPLE_METRICS
    assert grade == SetGrade(
        score=78,
        summary="solid set",
        strengths=["good depth"],
        issues=["knees cave on rep 2"],
        reps=[
            RepFeedback(rep_index=0, score=85, issues=[], timestamp_s=1.5),
            RepFeedback(rep_index=1, score=70, issues=["knees cave"], timestamp_s=4.0),
        ],
    )


def test_grade_set_strips_markdown_code_fences() -> None:
    fenced = f"```json\n{VALID_GRADE_JSON}\n```"

    def handler(request: httpx2.Request) -> httpx2.Response:
        return _chat_response(fenced)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        grade = grade_set(
            SAMPLE_METRICS,
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert grade.score == 78
    assert len(grade.reps) == 2


def test_grade_set_retries_once_on_invalid_json() -> None:
    responses = [_chat_response("not json at all"), _chat_response(VALID_GRADE_JSON)]
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        response = responses[calls]
        calls += 1
        return response

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        grade = grade_set(
            SAMPLE_METRICS,
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert calls == 2
    assert grade.summary == "solid set"


def test_grade_set_raises_after_two_invalid_responses(caplog: pytest.LogCaptureFixture) -> None:
    calls = 0
    api_key = "super-secret-api-key"

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return _chat_response("not json at all")

    with (
        caplog.at_level(logging.WARNING),
        httpx2.Client(transport=httpx2.MockTransport(handler)) as client,
        pytest.raises(GradingError) as exc_info,
    ):
        grade_set(
            SAMPLE_METRICS,
            api_key=api_key,
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert calls == 2
    message = str(exc_info.value)
    assert "invalid output after 2 attempts" in message
    assert "response_format" in message
    assert api_key not in message
    assert api_key not in caplog.text


def test_grade_set_retries_on_schema_mismatch() -> None:
    invalid_schema = json.dumps(
        {
            "score": 150,
            "summary": "too high",
            "strengths": [],
            "issues": [],
            "reps": [],
        }
    )
    responses = [_chat_response(invalid_schema), _chat_response(VALID_GRADE_JSON)]
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        response = responses[calls]
        calls += 1
        return response

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        grade = grade_set(
            SAMPLE_METRICS,
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert calls == 2
    assert grade.score == 78


def test_grade_set_raises_on_http_error_without_leaking_key() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={"error": "bad key"})

    with (
        httpx2.Client(transport=httpx2.MockTransport(handler)) as client,
        pytest.raises(GradingError) as exc_info,
    ):
        grade_set(
            SAMPLE_METRICS,
            api_key="super-secret-api-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    message = str(exc_info.value)
    assert "http 401" in message
    assert "super-secret-api-key" not in message


def test_grade_set_rejects_empty_api_key() -> None:
    with pytest.raises(GradingError) as exc_info:
        grade_set(
            SAMPLE_METRICS,
            api_key="",
            base_url="https://llm.example.test/v1",
            model="test-model",
        )

    assert "fallback_grade" in str(exc_info.value)


def test_fallback_grade_averages_rep_scores_with_timestamps() -> None:
    metrics: dict[str, object] = {
        "rep_scores": [90, 70, 50],
        "rep_timestamps_s": [1.0, 3.5, 6.0],
    }

    grade = fallback_grade(metrics)

    assert grade.score == 70
    assert [rep.score for rep in grade.reps] == [90, 70, 50]
    assert [rep.timestamp_s for rep in grade.reps] == [1.0, 3.5, 6.0]
    assert "weak reps: 2" in grade.issues
    assert "low average rep score" not in grade.issues


def test_fallback_grade_is_deterministic_without_rep_scores() -> None:
    metrics: dict[str, object] = {"exercise": "squat"}

    first = fallback_grade(metrics)
    second = fallback_grade(metrics)

    assert first == second
    assert first.score == 0
    assert first.reps == []
    assert "no rep scores available to grade" in first.issues


def test_fallback_grade_clamps_scores_and_skips_non_numeric_items() -> None:
    metrics: dict[str, object] = {"rep_scores": [120, -5, "bad", True, {"score": 80}]}

    grade = fallback_grade(metrics)

    assert [rep.score for rep in grade.reps] == [100, 0, 80]
    assert [rep.timestamp_s for rep in grade.reps] == [0.0, 0.0, 0.0]
    assert grade.score == 60
    assert "no weak reps" not in grade.strengths


def test_fallback_grade_preserves_rule_issues_from_metrics_reps() -> None:
    metrics: dict[str, object] = {
        "rep_scores": [65, 55],
        "reps": [
            {
                "index": 0,
                "score": 65,
                "issues": ["rep 1: lower hips below knees", "rep 1: keep torso more upright"],
            },
            {
                "index": 1,
                "score": 55,
                "issues": ["rep 2: lower hips below knees", "rep 2: keep knees behind toes"],
            },
        ],
    }

    grade = fallback_grade(metrics)

    assert grade.reps[0].issues == [
        "rep 1: lower hips below knees",
        "rep 1: keep torso more upright",
    ]
    assert grade.reps[1].issues == [
        "rep 2: lower hips below knees",
        "rep 2: keep knees behind toes",
    ]
    assert "rep 1: keep torso more upright" in grade.issues
    assert "rep 2: keep knees behind toes" in grade.issues
    assert "rep score below 60" not in grade.reps[1].issues
    assert "rep 2: keep knees behind toes" in grade.summary


def test_fallback_grade_adds_generic_issue_for_low_score_without_rule_issues() -> None:
    metrics: dict[str, object] = {
        "rep_scores": [55],
        "reps": [{"index": 0, "score": 55, "issues": []}],
    }

    grade = fallback_grade(metrics)

    assert grade.reps[0].issues == ["rep score below 60"]

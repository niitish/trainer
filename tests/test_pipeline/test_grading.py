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


COACHING_GRADE_JSON = json.dumps(
    {
        "score": 82,
        "summary": "one weak rep",
        "strengths": ["tempo held near 1.6 s"],
        "issues": ["rep 2 elbow depth too shallow"],
        "coaching": [
            "lower your chest more on rep 2 until elbows bend under 100 deg",
            "keep the 1.6 s tempo",
            "hold shoulder blades stable",
        ],
        "reps": [
            {
                "rep_index": 0,
                "score": 100,
                "issues": [],
                "timestamp_s": 0.5,
                "coaching": "clean rep: elbows bent to 70 deg against a 100 deg target.",
            },
            {
                "rep_index": 1,
                "score": 80,
                "issues": ["elbow depth too shallow"],
                "timestamp_s": 2.0,
                "coaching": (
                    "your elbows only bent to 128 deg, so you lost 20 pts and missed the "
                    "chest work. Lower your chest until your elbows bend under 100 deg."
                ),
            },
        ],
    }
)


def test_grade_set_parses_coaching_from_model_response() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return _chat_response(COACHING_GRADE_JSON)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        grade = grade_set(
            SAMPLE_METRICS,
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    assert len(grade.coaching) == 3
    assert grade.reps[0].coaching.startswith("clean rep")
    assert "lost 20 pts" in grade.reps[1].coaching


def test_grade_set_sends_scoring_and_penalties_to_model() -> None:
    metrics: dict[str, object] = {
        "exercise": "pushup",
        "rep_scores": [80],
        "scoring": {
            "max_score": 100,
            "rules": [
                {
                    "name": "elbow_depth",
                    "metric_key": "elbow_depth_deg",
                    "comparison": "max",
                    "target": 90.0,
                    "unit": "deg",
                    "penalty": 20,
                    "cue": "lower your chest",
                }
            ],
        },
        "reps": [
            {
                "index": 0,
                "issues": ["elbow depth too shallow"],
                "penalties": [
                    {
                        "rule_name": "elbow_depth",
                        "points_lost": 20,
                        "measured": 112.0,
                        "target": 90.0,
                    }
                ],
                "values": {"elbow_depth_deg": 112.0},
            }
        ],
    }
    captured: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return _chat_response(COACHING_GRADE_JSON)

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        grade_set(
            metrics,
            api_key="secret-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
            client=client,
        )

    body: dict[str, object] = json.loads(captured[0].content)
    messages = body["messages"]
    assert isinstance(messages, list)
    user_content = json.loads(messages[1]["content"])
    assert user_content["scoring"] == metrics["scoring"]
    user_reps = user_content["reps"]
    assert isinstance(user_reps, list)
    assert isinstance(user_reps[0], dict)
    assert user_reps[0]["penalties"] == [
        {
            "rule_name": "elbow_depth",
            "points_lost": 20,
            "measured": 112.0,
            "target": 90.0,
        }
    ]
    system_prompt = messages[0]["content"]
    assert "coaching" in system_prompt
    assert "lost 20 pts" in system_prompt


def test_fallback_grade_builds_coaching_from_rules_measurements_and_targets() -> None:
    metrics: dict[str, object] = {
        "exercise": "pushup",
        "scoring": {
            "max_score": 100,
            "rules": [
                {
                    "name": "elbow_depth",
                    "metric_key": "elbow_depth_deg",
                    "comparison": "max",
                    "target": 90.0,
                    "unit": "deg",
                    "penalty": 20,
                    "cue": "lower your chest",
                }
            ],
        },
        "reps": [
            {
                "index": 0,
                "score": 80,
                "issues": ["elbow depth too shallow"],
                "penalties": [
                    {
                        "rule_name": "elbow_depth",
                        "points_lost": 20,
                        "measured": 112.0,
                        "target": 90.0,
                    }
                ],
                "values": {"elbow_depth_deg": 112.0, "tempo_s": 1.5},
            },
            {
                "index": 1,
                "score": 100,
                "issues": [],
                "penalties": [],
                "values": {"elbow_depth_deg": 70.0, "tempo_s": 1.6},
            },
        ],
        "rep_scores": [80, 100],
        "rep_timestamps_s": [1.0, 3.0],
        "speed_drop_pct": 4.0,
    }

    grade = fallback_grade(metrics)

    assert "lost 20 pts" in grade.reps[0].coaching
    assert "112 deg" in grade.reps[0].coaching
    assert "at most 90 deg" in grade.reps[0].coaching
    assert "lower your chest" in grade.reps[0].coaching
    assert grade.reps[1].coaching.startswith("clean rep scored 100/100")
    assert "70 deg" in grade.reps[1].coaching
    assert 3 <= len(grade.coaching) <= 5
    assert any("speed dropped only 4%" in action for action in grade.coaching)
    assert any("fix elbow depth" in action for action in grade.coaching)

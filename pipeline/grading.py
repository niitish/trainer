"""llm grading client: pose metrics in, validated set grade out."""

import json
import logging
import uuid
from numbers import Real

import httpx2
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

MIN_SCORE = 0
MAX_SCORE = 100
REQUEST_TIMEOUT_S = 60.0
USER_AGENT = "ai-personal-trainer/0.1"


class GradingError(RuntimeError):
    """raised when the grading endpoint cannot produce a valid set grade."""


class RepFeedback(BaseModel):
    """per-rep form feedback returned by the grading model."""

    rep_index: int
    score: int = Field(ge=MIN_SCORE, le=MAX_SCORE)
    issues: list[str] = Field(default_factory=list)
    timestamp_s: float


class SetGrade(BaseModel):
    """validated grading result for a full workout set."""

    score: int = Field(ge=MIN_SCORE, le=MAX_SCORE)
    summary: str
    strengths: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    reps: list[RepFeedback] = Field(default_factory=list)


SYSTEM_PROMPT = (
    "you are a strict personal trainer grading a workout set. "
    "only use the numbers given in the metrics; never invent measurements. "
    "return json only, with no markdown or extra text, matching this json schema: "
    + json.dumps(SetGrade.model_json_schema())
)


def _strip_code_fences(text: str) -> str:
    """remove a wrapping markdown code fence from model output."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_grade_content(content: str) -> SetGrade:
    """parse model content into a validated set grade."""
    cleaned = _strip_code_fences(content)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid json: {exc.msg}") from exc
    try:
        return SetGrade.model_validate(data)
    except ValidationError as exc:
        error = exc.errors()[0]
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        raise ValueError(f"schema mismatch at {location}: {error['msg']}") from exc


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


def _request_grade(
    client: httpx2.Client,
    url: str,
    api_key: str,
    model: str,
    metrics: dict[str, object],
    session_id: str,
) -> SetGrade:
    """call the chat completions endpoint and validate the returned grade."""
    body: dict[str, object] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(metrics, sort_keys=True, default=str)},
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
        raise GradingError(
            f"grading endpoint returned http {status}; check model {model!r} and endpoint {url!r}"
        ) from exc
    except httpx2.HTTPError as exc:
        raise GradingError(
            f"could not reach grading endpoint {url!r}: {type(exc).__name__}"
        ) from exc
    content = _extract_content(response)
    return _parse_grade_content(content)


def _grade_with_client(
    client: httpx2.Client,
    url: str,
    api_key: str,
    model: str,
    metrics: dict[str, object],
    session_id: str,
) -> SetGrade:
    """attempt grading twice when the model output is invalid."""
    attempts = 2
    last_error = "unknown error"
    for attempt in range(1, attempts + 1):
        try:
            return _request_grade(client, url, api_key, model, metrics, session_id)
        except ValueError as exc:
            last_error = str(exc)
            logger.warning(
                "grading attempt %d/%d returned invalid output: %s", attempt, attempts, last_error
            )
    raise GradingError(
        f"grading model {model!r} returned invalid output after {attempts} attempts: "
        f"{last_error}; check that the model supports json response_format"
    )


def grade_set(
    metrics: dict[str, object],
    api_key: str,
    base_url: str,
    model: str,
    client: httpx2.Client | None = None,
) -> SetGrade:
    """grade a workout set by calling an openai-compatible chat completions endpoint."""
    if not api_key:
        raise GradingError("grading api key is empty; pass an api key or use fallback_grade")
    url = f"{base_url.rstrip('/')}/chat/completions"
    session_id = uuid.uuid4().hex
    if client is not None:
        return _grade_with_client(client, url, api_key, model, metrics, session_id)
    timeout = httpx2.Timeout(REQUEST_TIMEOUT_S)
    with httpx2.Client(timeout=timeout) as owned_client:
        return _grade_with_client(owned_client, url, api_key, model, metrics, session_id)


def _is_number(value: object) -> bool:
    """return true for real numbers but not booleans."""
    return isinstance(value, Real) and not isinstance(value, bool)


def _extract_rep_scores(raw_scores: object) -> list[float]:
    """read numeric rep scores from metric values."""
    if not isinstance(raw_scores, list):
        return []
    scores: list[float] = []
    for item in raw_scores:
        if _is_number(item):
            scores.append(float(item))
        elif isinstance(item, dict) and _is_number(item.get("score")):
            score = item["score"]
            if _is_number(score):
                scores.append(float(score))
    return scores


def _extract_rep_timestamps(raw_timestamps: object) -> list[float]:
    """read optional rep timestamps in seconds from metric values."""
    if not isinstance(raw_timestamps, list):
        return []
    return [float(item) for item in raw_timestamps if _is_number(item)]


def _extract_rep_issues(raw_reps: object) -> list[list[str]]:
    """read per-rep rule issues from the metrics reps list."""
    if not isinstance(raw_reps, list):
        return []
    issues_by_rep: list[list[str]] = []
    for item in raw_reps:
        issues: list[str] = []
        if isinstance(item, dict):
            raw_issues = item.get("issues")
            if isinstance(raw_issues, list):
                issues = [
                    issue.strip()
                    for issue in raw_issues
                    if isinstance(issue, str) and issue.strip()
                ]
        issues_by_rep.append(issues)
    return issues_by_rep


def fallback_grade(metrics: dict[str, object]) -> SetGrade:
    """build a deterministic grade from metrics without calling an llm."""
    scores = [
        max(MIN_SCORE, min(MAX_SCORE, round(score)))
        for score in _extract_rep_scores(metrics.get("rep_scores"))
    ]
    if not scores:
        return SetGrade(
            score=MIN_SCORE,
            summary="fallback grade: no rep scores available",
            strengths=[],
            issues=["no rep scores available to grade"],
            reps=[],
        )
    timestamps = _extract_rep_timestamps(metrics.get("rep_timestamps_s"))
    issues_by_rep = _extract_rep_issues(metrics.get("reps"))
    reps: list[RepFeedback] = []
    for index, score in enumerate(scores):
        rep_issues = list(issues_by_rep[index]) if index < len(issues_by_rep) else []
        if score < 60 and not rep_issues:
            rep_issues.append("rep score below 60")
        reps.append(
            RepFeedback(
                rep_index=index,
                score=score,
                issues=rep_issues,
                timestamp_s=timestamps[index] if index < len(timestamps) else 0.0,
            )
        )
    average = round(sum(scores) / len(scores))
    strengths: list[str] = []
    issues: list[str] = []
    if average >= 80:
        strengths.append("high average rep score")
    if all(score >= 60 for score in scores):
        strengths.append("no weak reps")
    if average < 60:
        issues.append("low average rep score")
    weak_indices = [str(rep.rep_index) for rep in reps if rep.score < 60]
    if weak_indices:
        issues.append(f"weak reps: {', '.join(weak_indices)}")
    for rep in reps:
        for rep_issue in rep.issues:
            if rep_issue not in issues:
                issues.append(rep_issue)
    summary = f"fallback grade: {len(reps)} reps averaged {average}"
    if issues:
        summary = f"{summary}; issues: {'; '.join(issues)}"
    return SetGrade(
        score=average,
        summary=summary,
        strengths=strengths,
        issues=issues,
        reps=reps,
    )

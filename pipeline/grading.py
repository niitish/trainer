"""llm grading client: pose metrics in, validated set grade out."""

import json
import logging
import math
import uuid
from dataclasses import dataclass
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
    coaching: str = ""


class SetGrade(BaseModel):
    """validated grading result for a full workout set."""

    score: int = Field(ge=MIN_SCORE, le=MAX_SCORE)
    summary: str
    strengths: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    reps: list[RepFeedback] = Field(default_factory=list)
    coaching: list[str] = Field(default_factory=list)


SYSTEM_PROMPT = (
    "you are a strict personal trainer and coach grading a workout set. "
    "only use the numbers given in the metrics; never invent measurements. "
    "the metrics include per-rep measured values, rule penalties with points_lost, measured and "
    "target, and a scoring map of rules with target, unit, penalty and cue; cite lost points "
    "from penalties using the given numbers (for example 'lost 20 pts for hip pike'). "
    "for every flagged issue, explain in plain words what happened using the measured numbers "
    "from the metrics (for example: 'your elbows only bent to 112 deg; the target is under 90'), "
    "say why it matters (injury risk or lost effect), and give one concrete cue to fix it. "
    "the per-rep coaching field must be 2-3 sentences for that rep, explicit about what went "
    "wrong and how to fix it; an empty string for a clean rep is not allowed, say what was good "
    "using the numbers. "
    "the set-level coaching field must contain 3-5 prioritized action points for the whole set. "
    "comment on strengths with numbers, tempo, and speed drop across the set when present. "
    "return json only, with no markdown or extra text, matching this json schema: "
    + json.dumps(SetGrade.model_json_schema())
)


@dataclass(frozen=True)
class _RuleInfo:
    """rule details copied from the scoring map for deterministic coaching text."""

    name: str
    metric_key: str
    comparison: str
    target: float
    unit: str
    penalty: int
    cue: str


@dataclass(frozen=True)
class _PenaltyInfo:
    """one rule penalty copied from a rep in the metrics payload."""

    rule_name: str
    points_lost: int
    measured: float | None
    target: float | None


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


def _number_or_none(value: object) -> float | None:
    """return a finite float when value is a real number, else none."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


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


def _extract_rep_values(raw_reps: object) -> list[dict[str, float]]:
    """read per-rep measured values from the metrics reps list."""
    if not isinstance(raw_reps, list):
        return []
    values_by_rep: list[dict[str, float]] = []
    for item in raw_reps:
        values: dict[str, float] = {}
        if isinstance(item, dict):
            raw_values = item.get("values")
            if isinstance(raw_values, dict):
                for key, value in raw_values.items():
                    number = _number_or_none(value)
                    if isinstance(key, str) and number is not None:
                        values[key] = number
        values_by_rep.append(values)
    return values_by_rep


def _extract_rep_penalties(raw_reps: object) -> list[list[_PenaltyInfo]]:
    """read per-rep rule penalties from the metrics reps list."""
    if not isinstance(raw_reps, list):
        return []
    penalties_by_rep: list[list[_PenaltyInfo]] = []
    for item in raw_reps:
        penalties: list[_PenaltyInfo] = []
        if isinstance(item, dict):
            raw_penalties = item.get("penalties")
            if isinstance(raw_penalties, list):
                for raw_penalty in raw_penalties:
                    if not isinstance(raw_penalty, dict):
                        continue
                    rule_name = raw_penalty.get("rule_name")
                    if not isinstance(rule_name, str) or not rule_name.strip():
                        continue
                    points = _number_or_none(raw_penalty.get("points_lost"))
                    if points is None:
                        continue
                    penalties.append(
                        _PenaltyInfo(
                            rule_name=rule_name.strip(),
                            points_lost=round(points),
                            measured=_number_or_none(raw_penalty.get("measured")),
                            target=_number_or_none(raw_penalty.get("target")),
                        )
                    )
        penalties_by_rep.append(penalties)
    return penalties_by_rep


def _parse_scoring_rules(metrics: dict[str, object]) -> dict[str, _RuleInfo]:
    """read the scoring rule map from metrics for deterministic coaching text."""
    raw_scoring = metrics.get("scoring")
    if not isinstance(raw_scoring, dict):
        return {}
    raw_rules = raw_scoring.get("rules")
    if not isinstance(raw_rules, list):
        return {}
    rules: dict[str, _RuleInfo] = {}
    for raw_rule in raw_rules:
        if not isinstance(raw_rule, dict):
            continue
        name = raw_rule.get("name")
        metric_key = raw_rule.get("metric_key")
        comparison = raw_rule.get("comparison")
        unit = raw_rule.get("unit")
        cue = raw_rule.get("cue")
        target = _number_or_none(raw_rule.get("target"))
        penalty = _number_or_none(raw_rule.get("penalty"))
        if not (
            isinstance(name, str)
            and isinstance(metric_key, str)
            and isinstance(comparison, str)
            and isinstance(unit, str)
            and isinstance(cue, str)
            and target is not None
            and penalty is not None
        ):
            continue
        rules[name] = _RuleInfo(
            name=name,
            metric_key=metric_key,
            comparison=comparison,
            target=target,
            unit=unit,
            penalty=round(penalty),
            cue=cue,
        )
    return rules


def _format_number(value: float) -> str:
    """format a measurement with at most one decimal place."""
    rounded = round(value, 1)
    if rounded == round(rounded):
        return str(round(rounded))
    return f"{rounded:.1f}"


def _format_measured(measured: float | None, unit: str) -> str | None:
    """format a measured value with its unit, or none when missing."""
    if measured is None or not math.isfinite(measured):
        return None
    unit_suffix = f" {unit}" if unit else ""
    return f"{_format_number(measured)}{unit_suffix}"


def _format_target(comparison: str, target: float | None, unit: str) -> str:
    """format a rule target threshold in plain words."""
    if target is None:
        return "target unknown"
    unit_suffix = f" {unit}" if unit else ""
    if comparison == "max":
        return f"target at most {_format_number(target)}{unit_suffix}"
    if comparison == "min":
        return f"target at least {_format_number(target)}{unit_suffix}"
    return f"target {_format_number(target)}{unit_suffix}"


def _fallback_rep_coaching(
    *,
    score: int,
    issues: list[str],
    penalties: list[_PenaltyInfo],
    values: dict[str, float],
    rules_by_name: dict[str, _RuleInfo],
) -> str:
    """build deterministic coaching text for one rep from rules and measurements."""
    if penalties:
        total_lost = sum(penalty.points_lost for penalty in penalties)
        problem_parts: list[str] = []
        cue_parts: list[str] = []
        for penalty in penalties:
            rule = rules_by_name.get(penalty.rule_name)
            label = (
                rule.name.replace("_", " ")
                if rule is not None
                else penalty.rule_name.replace("_", " ")
            )
            unit = rule.unit if rule is not None else ""
            comparison = rule.comparison if rule is not None else ""
            target = (
                penalty.target
                if penalty.target is not None
                else rule.target
                if rule is not None
                else None
            )
            measured_text = _format_measured(penalty.measured, unit)
            target_text = _format_target(comparison, target, unit)
            if measured_text is None:
                problem_parts.append(
                    f"{label} (not measured; {target_text}, -{penalty.points_lost} pts)"
                )
            else:
                problem_parts.append(
                    f"{label} (measured {measured_text}; {target_text}, -{penalty.points_lost} pts)"
                )
            if rule is not None and rule.cue not in cue_parts:
                cue_parts.append(rule.cue)
        first = f"lost {total_lost} pts: " + "; ".join(problem_parts) + "."
        if cue_parts:
            return f"{first} Fix it: {'; '.join(cue_parts)}."
        return f"{first} Fix these to recover the lost points next rep."
    if issues:
        issue_text = "; ".join(issues)
        return (
            f"scored {score}/100 with these form issues: {issue_text}. "
            "Fix each cue on the next rep."
        )
    good_parts: list[str] = []
    for rule in rules_by_name.values():
        measured = values.get(rule.metric_key)
        if measured is None:
            continue
        measured_text = _format_measured(measured, rule.unit)
        if measured_text is None:
            continue
        target_text = _format_target(rule.comparison, rule.target, rule.unit)
        good_parts.append(f"{rule.name.replace('_', ' ')} {measured_text} ({target_text})")
    first = f"clean rep scored {score}/100 with every rule passed."
    if good_parts:
        return f"{first} Good: {'; '.join(good_parts[:3])}."
    return f"{first} Keep the same control and form next rep."


def _fallback_set_coaching(
    *,
    reps: list[RepFeedback],
    scores: list[int],
    penalties_by_rep: list[list[_PenaltyInfo]],
    values_by_rep: list[dict[str, float]],
    rules_by_name: dict[str, _RuleInfo],
    speed_drop_pct: float | None,
    average: int,
) -> list[str]:
    """build 3-5 prioritized deterministic set-level action points."""
    totals: dict[str, int] = {}
    counts: dict[str, int] = {}
    worst_measured: dict[str, float] = {}
    for rep_penalties in penalties_by_rep:
        for penalty in rep_penalties:
            totals[penalty.rule_name] = totals.get(penalty.rule_name, 0) + penalty.points_lost
            counts[penalty.rule_name] = counts.get(penalty.rule_name, 0) + 1
            if penalty.measured is None:
                continue
            rule = rules_by_name.get(penalty.rule_name)
            previous = worst_measured.get(penalty.rule_name)
            if previous is None:
                worst_measured[penalty.rule_name] = penalty.measured
            elif rule is not None and rule.comparison == "max":
                worst_measured[penalty.rule_name] = max(previous, penalty.measured)
            else:
                worst_measured[penalty.rule_name] = min(previous, penalty.measured)

    actions: list[str] = []
    ordered_names = sorted(
        totals,
        key=lambda name: (-totals[name], -counts.get(name, 0), name),
    )
    for rule_name in ordered_names[:5]:
        rule = rules_by_name.get(rule_name)
        label = rule.name.replace("_", " ") if rule is not None else rule_name.replace("_", " ")
        unit = rule.unit if rule is not None else ""
        comparison = rule.comparison if rule is not None else ""
        target_text = _format_target(comparison, rule.target if rule is not None else None, unit)
        measured_text = _format_measured(worst_measured.get(rule_name), unit)
        detail = f"worst measured {measured_text}, " if measured_text is not None else ""
        cue = f"; {rule.cue}" if rule is not None else ""
        actions.append(
            f"fix {label}: lost {totals[rule_name]} pts across {counts[rule_name]} rep(s) "
            f"({detail}{target_text}){cue}"
        )
    if not actions:
        seen_issues: list[str] = []
        for rep in reps:
            for issue in rep.issues:
                if issue not in seen_issues:
                    seen_issues.append(issue)
        for issue in seen_issues[:5]:
            actions.append(f"fix: {issue}")

    clean_count = 0
    for index, rep in enumerate(reps):
        rep_penalties = penalties_by_rep[index] if index < len(penalties_by_rep) else []
        if not rep.issues and not rep_penalties:
            clean_count += 1

    tempo_values: list[float] = []
    for values in values_by_rep:
        tempo = values.get("tempo_s")
        if tempo is None and "descent_s" in values and "ascent_s" in values:
            tempo = values["descent_s"] + values["ascent_s"]
        if tempo is not None and math.isfinite(tempo):
            tempo_values.append(tempo)

    candidates: list[str] = []
    if speed_drop_pct is not None and math.isfinite(speed_drop_pct):
        if speed_drop_pct > 10.0:
            candidates.append(
                f"pace the set: speed dropped {_format_number(speed_drop_pct)}% from the first "
                "rep to the last; hold steady speed through the final rep"
            )
        else:
            candidates.append(
                f"keep your pace: speed dropped only {_format_number(speed_drop_pct)}% across "
                "the set"
            )
    if clean_count > 0:
        candidates.append(
            f"keep what worked: {clean_count} of {len(reps)} reps passed every rule "
            f"(average {average}/100)"
        )
    else:
        candidates.append(
            f"slow down: 0 of {len(reps)} reps passed every rule "
            f"(average {average}/100); hit each target before adding speed"
        )
    if tempo_values:
        average_tempo = sum(tempo_values) / len(tempo_values)
        candidates.append(
            f"hold tempo controlled: average rep tempo {_format_number(average_tempo)} s"
        )
    if scores:
        lowest_index = min(range(len(scores)), key=lambda index: scores[index])
        candidates.append(f"focus on rep {lowest_index + 1}: it scored {scores[lowest_index]}/100")
    for candidate in candidates:
        if len(actions) >= 3:
            break
        if candidate not in actions:
            actions.append(candidate)
    return actions[:5]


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
            coaching=["no reps to coach: check the camera angle and exercise choice"],
        )
    timestamps = _extract_rep_timestamps(metrics.get("rep_timestamps_s"))
    issues_by_rep = _extract_rep_issues(metrics.get("reps"))
    values_by_rep = _extract_rep_values(metrics.get("reps"))
    penalties_by_rep = _extract_rep_penalties(metrics.get("reps"))
    rules_by_name = _parse_scoring_rules(metrics)
    speed_drop_pct = _number_or_none(metrics.get("speed_drop_pct"))
    reps: list[RepFeedback] = []
    for index, score in enumerate(scores):
        rep_issues = list(issues_by_rep[index]) if index < len(issues_by_rep) else []
        if score < 60 and not rep_issues:
            rep_issues.append("rep score below 60")
        rep_values = values_by_rep[index] if index < len(values_by_rep) else {}
        rep_penalties = penalties_by_rep[index] if index < len(penalties_by_rep) else []
        rep_coaching = _fallback_rep_coaching(
            score=score,
            issues=rep_issues,
            penalties=rep_penalties,
            values=rep_values,
            rules_by_name=rules_by_name,
        )
        reps.append(
            RepFeedback(
                rep_index=index,
                score=score,
                issues=rep_issues,
                timestamp_s=timestamps[index] if index < len(timestamps) else 0.0,
                coaching=rep_coaching,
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
    set_coaching = _fallback_set_coaching(
        reps=reps,
        scores=scores,
        penalties_by_rep=penalties_by_rep,
        values_by_rep=values_by_rep,
        rules_by_name=rules_by_name,
        speed_drop_pct=speed_drop_pct,
        average=average,
    )
    return SetGrade(
        score=average,
        summary=summary,
        strengths=strengths,
        issues=issues,
        reps=reps,
        coaching=set_coaching,
    )

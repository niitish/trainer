"""end-to-end workout video analysis: video in, graded job artifacts out."""

import json
import logging
import math
from collections.abc import Callable
from pathlib import Path

from pipeline import calibrate, detect, exercises, grading, ingest, overlay, pose, smooth
from pipeline.exercises.base import Penalty, RepMetrics, Rule
from pipeline.grading import SetGrade

logger = logging.getLogger(__name__)

MAX_ANALYSIS_FPS = 15.0
_SPEED_VALUE_KEYS = ("ascent_speed_mps", "avg_pull_speed_mps")


def _report_progress(
    on_progress: Callable[[float, str], None] | None,
    progress: float,
    stage: str,
) -> None:
    if on_progress is not None:
        on_progress(progress, stage)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _finite_or_none(value: float) -> float | None:
    if math.isfinite(value):
        return float(value)
    return None


def _rep_speed_mps(values: dict[str, float]) -> float | None:
    for key in _SPEED_VALUE_KEYS:
        if key not in values:
            continue
        value = float(values[key])
        if math.isfinite(value):
            return value
    return None


def _speed_drop_pct(rep_metrics: list[RepMetrics]) -> float | None:
    """first-vs-last rep speed drop across the set when a speed value exists."""
    if not rep_metrics:
        return None
    first_speed = _rep_speed_mps(rep_metrics[0].values)
    last_speed = _rep_speed_mps(rep_metrics[-1].values)
    if first_speed is None or last_speed is None or first_speed <= 0.0:
        return None
    return (first_speed - last_speed) / first_speed * 100.0


def _penalty_payload(penalty: Penalty) -> dict[str, object]:
    measured = None if penalty.measured is None else _finite_or_none(float(penalty.measured))
    return {
        "rule_name": penalty.rule_name,
        "points_lost": int(penalty.points_lost),
        "measured": measured,
        "target": float(penalty.target),
    }


def _scoring_payload(rules: tuple[Rule, ...]) -> dict[str, object]:
    return {
        "max_score": int(grading.MAX_SCORE),
        "rules": [
            {
                "name": rule.name,
                "metric_key": rule.metric_key,
                "comparison": rule.comparison,
                "target": float(rule.target),
                "unit": rule.unit,
                "penalty": int(rule.penalty),
                "cue": rule.cue,
            }
            for rule in rules
        ],
    }


def _build_metrics(
    exercise_name: str,
    detection_confidence: float,
    detection_reason: str | None,
    px_per_cm: float,
    rep_metrics: list[RepMetrics],
    rules: tuple[Rule, ...],
) -> dict[str, object]:
    reps_payload: list[dict[str, object]] = []
    rep_scores: list[int] = []
    for rep_metric in rep_metrics:
        rep = rep_metric.rep
        reps_payload.append(
            {
                "index": int(rep.index),
                "start_s": float(rep.start_s),
                "bottom_s": float(rep.bottom_s),
                "end_s": float(rep.end_s),
                "score": int(rep_metric.score),
                "issues": list(rep_metric.issues),
                "penalties": [_penalty_payload(penalty) for penalty in rep_metric.penalties],
                "values": {
                    key: _finite_or_none(float(value)) for key, value in rep_metric.values.items()
                },
            }
        )
        rep_scores.append(int(rep_metric.score))
    return {
        "exercise": exercise_name,
        "detected_exercise": exercise_name,
        "detection_confidence": detection_confidence,
        "detection_reason": detection_reason,
        "px_per_cm": float(px_per_cm),
        "scoring": _scoring_payload(rules),
        "reps": reps_payload,
        "speed_drop_pct": _speed_drop_pct(rep_metrics),
        "rep_scores": rep_scores,
    }


def _grade_metrics(
    metrics: dict[str, object],
    *,
    api_key: str | None,
    base_url: str,
    model: str,
) -> SetGrade:
    if api_key is None or not api_key.strip():
        logger.warning("using fallback grade: no grading api key configured")
        return grading.fallback_grade(metrics)
    try:
        return grading.grade_set(
            metrics,
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
    except grading.GradingError as error:
        logger.warning("using fallback grade after grading error: %s", error)
        return grading.fallback_grade(metrics)


def _build_grade_payload(
    set_grade: SetGrade,
    rep_metrics: list[RepMetrics],
    rules: tuple[Rule, ...],
    *,
    exercise_name: str,
    detection_confidence: float,
    detection_reason: str | None,
) -> dict[str, object]:
    feedback_by_index = {feedback.rep_index: feedback for feedback in set_grade.reps}
    reps_payload: list[dict[str, object]] = []
    for rep_metric in rep_metrics:
        rep = rep_metric.rep
        feedback = feedback_by_index.get(rep.index)
        if feedback is not None:
            score = int(feedback.score)
            issues = list(rep_metric.issues)
            for issue in feedback.issues:
                if issue not in issues:
                    issues.append(issue)
            timestamp_s = float(feedback.timestamp_s)
            coaching = feedback.coaching
        else:
            score = int(rep_metric.score)
            issues = list(rep_metric.issues)
            timestamp_s = float(rep.bottom_s)
            coaching = ""
        reps_payload.append(
            {
                "index": int(rep.index),
                "score": score,
                "issues": issues,
                "timestamp_s": timestamp_s,
                "start_s": float(rep.start_s),
                "end_s": float(rep.end_s),
                "coaching": coaching,
                "penalties": [_penalty_payload(penalty) for penalty in rep_metric.penalties],
            }
        )
    return {
        "score": int(set_grade.score),
        "summary": set_grade.summary,
        "strengths": list(set_grade.strengths),
        "issues": list(set_grade.issues),
        "coaching": list(set_grade.coaching),
        "scoring": _scoring_payload(rules),
        "exercise": exercise_name,
        "detected_exercise": exercise_name,
        "detection_confidence": detection_confidence,
        "detection_reason": detection_reason,
        "reps": reps_payload,
    }


def _rep_spans(rep_metrics: list[RepMetrics]) -> list[overlay.RepSpan]:
    return [
        overlay.RepSpan(
            index=int(rep_metric.rep.index),
            start_s=float(rep_metric.rep.start_s),
            end_s=float(rep_metric.rep.end_s),
            score=int(rep_metric.score),
        )
        for rep_metric in rep_metrics
    ]


def _clamp_confidence(confidence: float) -> float:
    return max(0.0, min(1.0, float(confidence)))


def analyze_video(
    video_path: Path,
    job_dir: Path,
    *,
    exercise_name: str | None = None,
    model_path: Path,
    api_key: str | None,
    base_url: str,
    model: str,
    on_progress: Callable[[float, str], None] | None = None,
) -> None:
    """run the full analysis pipeline and write job artifacts into job_dir."""
    _report_progress(on_progress, 0.0, "probe+decode")
    info = ingest.probe_video(video_path)
    target_fps = min(float(info.fps), MAX_ANALYSIS_FPS)
    frames = ingest.iter_frames(video_path, target_fps)

    _report_progress(on_progress, 0.1, "pose")
    raw_track = pose.extract_pose(
        frames,
        model_path,
        fps=target_fps,
        width_px=info.width_px,
        height_px=info.height_px,
    )

    _report_progress(on_progress, 0.5, "smooth")
    track = smooth.smooth_track(raw_track)

    job_dir.mkdir(parents=True, exist_ok=True)
    _write_json(job_dir / "landmarks.json", pose.track_to_dict(track))

    if exercise_name is None:
        _report_progress(on_progress, 0.55, "detect")
        detection = detect.detect_exercise(
            track,
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        resolved_exercise_name = detection.name
        detection_confidence = _clamp_confidence(detection.confidence)
        detection_reason: str | None = detection.reason
    else:
        resolved_exercise_name = exercise_name
        detection_confidence = 1.0
        detection_reason = None

    exercise = exercises.get_exercise(resolved_exercise_name)

    _report_progress(on_progress, 0.6, "calibrate")
    px_per_cm = calibrate.estimate_px_per_cm(track)

    _report_progress(on_progress, 0.68, "exercise.analyze")
    rep_metrics = exercise.analyze(track, px_per_cm)
    if not rep_metrics:
        raise ValueError(
            f"no reps found in {video_path} for exercise {resolved_exercise_name!r}; "
            "check the camera angle and exercise choice"
        )

    metrics = _build_metrics(
        resolved_exercise_name,
        detection_confidence,
        detection_reason,
        px_per_cm,
        rep_metrics,
        exercise.rules,
    )
    _write_json(job_dir / "metrics.json", metrics)

    _report_progress(on_progress, 0.78, "grade")
    set_grade = _grade_metrics(metrics, api_key=api_key, base_url=base_url, model=model)
    grade_payload = _build_grade_payload(
        set_grade,
        rep_metrics,
        exercise.rules,
        exercise_name=resolved_exercise_name,
        detection_confidence=detection_confidence,
        detection_reason=detection_reason,
    )
    _write_json(job_dir / "grade.json", grade_payload)

    _report_progress(on_progress, 0.88, "overlay")
    overlay.render_overlay(
        video_path,
        track,
        _rep_spans(rep_metrics),
        job_dir / "overlay.mp4",
        chart_signal=exercise.signal(track),
    )

    _report_progress(on_progress, 1.0, "done")

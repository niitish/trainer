"""command-line entry point: python -m trainer videos/squat.mp4."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from app.core import config
from app.core.config import Settings
from pipeline import analysis
from pipeline.exercises import EXERCISE_NAMES


@dataclass(frozen=True)
class _RuleSummary:
    name: str
    comparison: str
    target: float
    unit: str
    penalty: int


@dataclass(frozen=True)
class _RepSummary:
    index: int
    score: int
    issues: list[str]
    coaching: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class _GradeSummary:
    score: int
    summary: str
    coaching: list[str]
    scoring: list[_RuleSummary]
    reps: list[_RepSummary]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trainer",
        description="Analyze a workout video and grade each rep.",
    )
    parser.add_argument("video", type=Path, help="Path to the workout video.")
    parser.add_argument(
        "--exercise",
        choices=EXERCISE_NAMES,
        default=None,
        help="Exercise to analyze (defaults to guessing from the filename).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (defaults to jobs/cli-<video-stem>).",
    )
    return parser


def get_settings() -> Settings:
    """read app settings lazily through the config module."""
    return config.get_settings()


def _guess_exercise(video_path: Path) -> str | None:
    stem = video_path.stem.lower()
    for name in EXERCISE_NAMES:
        if name in stem:
            return name
    return None


def _as_dict(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise RuntimeError(f"grade.json {name} must be a json object")
    return cast(dict[str, object], value)


def _as_list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise RuntimeError(f"grade.json {name} must be a json list")
    return cast(list[object], value)


def _as_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"grade.json {name} must be an integer")
    return value


def _as_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"grade.json {name} must be a number")
    return float(value)


def _as_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise RuntimeError(f"grade.json {name} must be a string")
    return value


def _as_str_list(value: object, name: str) -> list[str]:
    items = _as_list(value, name)
    strings: list[str] = []
    for position, item in enumerate(items):
        strings.append(_as_str(item, f"{name}[{position}]"))
    return strings


def _load_scoring(payload: dict[str, object]) -> list[_RuleSummary]:
    raw_scoring = payload.get("scoring")
    if raw_scoring is None:
        return []
    scoring = _as_dict(raw_scoring, "scoring")
    raw_rules = scoring.get("rules", [])
    if raw_rules is None:
        return []
    rules: list[_RuleSummary] = []
    for position, raw_rule in enumerate(_as_list(raw_rules, "scoring.rules")):
        name = f"scoring.rules[{position}]"
        rule = _as_dict(raw_rule, name)
        comparison = _as_str(rule.get("comparison"), f"{name}.comparison")
        if comparison not in ("min", "max"):
            raise RuntimeError(f"grade.json {name}.comparison must be min or max")
        rules.append(
            _RuleSummary(
                name=_as_str(rule.get("name"), f"{name}.name"),
                comparison=comparison,
                target=_as_float(rule.get("target"), f"{name}.target"),
                unit=_as_str(rule.get("unit"), f"{name}.unit"),
                penalty=_as_int(rule.get("penalty"), f"{name}.penalty"),
            )
        )
    return rules


def _load_grade(grade_path: Path) -> _GradeSummary:
    try:
        raw: object = json.loads(grade_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"could not read grade file {grade_path}: {error}") from error
    payload = _as_dict(raw, "root")
    raw_reps = _as_list(payload.get("reps"), "reps")
    reps: list[_RepSummary] = []
    for position, raw_rep in enumerate(raw_reps):
        rep = _as_dict(raw_rep, f"reps[{position}]")
        reps.append(
            _RepSummary(
                index=_as_int(rep.get("index"), f"reps[{position}].index"),
                score=_as_int(rep.get("score"), f"reps[{position}].score"),
                issues=_as_str_list(rep.get("issues"), f"reps[{position}].issues"),
                coaching=_as_str(rep.get("coaching", ""), f"reps[{position}].coaching"),
                start_s=_as_float(rep.get("start_s"), f"reps[{position}].start_s"),
                end_s=_as_float(rep.get("end_s"), f"reps[{position}].end_s"),
            )
        )
    raw_coaching = payload.get("coaching", [])
    if raw_coaching is None:
        raw_coaching = []
    return _GradeSummary(
        score=_as_int(payload.get("score"), "score"),
        summary=_as_str(payload.get("summary"), "summary"),
        coaching=_as_str_list(raw_coaching, "coaching"),
        scoring=_load_scoring(payload),
        reps=reps,
    )


def _format_number(value: float) -> str:
    rounded = round(value, 1)
    if rounded == round(rounded):
        return str(round(rounded))
    return f"{rounded:.1f}"


def _format_target(rule: _RuleSummary) -> str:
    symbol = "<=" if rule.comparison == "max" else ">="
    unit = f" {rule.unit}" if rule.unit else ""
    return f"{symbol} {_format_number(rule.target)}{unit}"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video_path: Path = args.video
    if not video_path.is_file():
        print(f"error: video not found: {video_path}")
        return 1

    exercise_name: str | None = args.exercise
    if exercise_name is None:
        exercise_name = _guess_exercise(video_path)
    if exercise_name is None:
        valid_names = ", ".join(EXERCISE_NAMES)
        print(
            f"error: could not guess exercise from {video_path.name!r}; "
            f"pass --exercise with one of: {valid_names}"
        )
        return 2

    settings = get_settings()
    out_dir: Path = (
        args.out if args.out is not None else settings.jobs_dir / f"cli-{video_path.stem}"
    )
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(f"error: could not create output directory {out_dir}: {error}")
        return 1

    api_key = (
        settings.opencode_api_key.get_secret_value()
        if settings.opencode_api_key is not None
        else None
    )

    def on_progress(progress: float, stage: str) -> None:
        percent = round(max(0.0, min(1.0, progress)) * 100)
        print(f"progress {percent:3d}%: {stage}", flush=True)

    try:
        analysis.analyze_video(
            video_path,
            exercise_name,
            out_dir,
            model_path=settings.pose_model_path,
            api_key=api_key,
            base_url=settings.opencode_base_url,
            model=settings.opencode_model,
            on_progress=on_progress,
        )
        grade = _load_grade(out_dir / "grade.json")
    except Exception as error:
        print(f"error: {error}")
        return 1

    print(f"Score: {grade.score}/100")
    print(f"Summary: {grade.summary}")
    if grade.coaching:
        print("Coaching:")
        for action in grade.coaching:
            print(f"  - {action}")
    if grade.scoring:
        rule_width = max(len("rule"), *(len(rule.name) for rule in grade.scoring))
        target_width = max(len("target"), *(len(_format_target(rule)) for rule in grade.scoring))
        print("Score map:")
        print(f"  {'rule':<{rule_width}}  {'target':<{target_width}}  points")
        for rule in grade.scoring:
            print(
                f"  {rule.name:<{rule_width}}  "
                f"{_format_target(rule):<{target_width}}  -{rule.penalty}"
            )
    for rep in grade.reps:
        issue_text = "; ".join(rep.issues) if rep.issues else "no issues"
        print(
            f"Rep {rep.index + 1}: {rep.score}/100 "
            f"[{rep.start_s:.1f}s-{rep.end_s:.1f}s] {issue_text}"
        )
        if rep.coaching:
            print(f"  coaching: {rep.coaching}")
    print(f"Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

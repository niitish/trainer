"""tests for the end-to-end analysis orchestration and exercise registry."""

import json
import logging
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from pipeline import (
    analysis,
    calibrate,
    detect,
    exercises,
    grading,
    ingest,
    overlay,
    pose,
    smooth,
)
from pipeline.exercises.base import Exercise, Penalty, RepMetrics, Rule
from pipeline.grading import GradingError, RepFeedback, SetGrade
from pipeline.pose import LANDMARK_COUNT, PoseTrack
from pipeline.reps import Rep

JOB_DIR_NAME = "job"

_SAMPLE_RULES: tuple[Rule, ...] = (
    Rule(
        name="back_angle",
        metric_key="back_angle_deg",
        comparison="max",
        target=35.0,
        unit="deg",
        penalty=20,
        cue="keep torso more upright",
    ),
)

_SAMPLE_SCORING: dict[str, object] = {
    "max_score": 100,
    "rules": [
        {
            "name": "back_angle",
            "metric_key": "back_angle_deg",
            "comparison": "max",
            "target": 35.0,
            "unit": "deg",
            "penalty": 20,
            "cue": "keep torso more upright",
        }
    ],
}


def _make_track() -> PoseTrack:
    timestamps_s = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    points = np.full((5, LANDMARK_COUNT, 2), 0.5, dtype=np.float64)
    visibility = np.ones((5, LANDMARK_COUNT), dtype=np.float64)
    return PoseTrack(
        fps=2.5,
        width_px=64,
        height_px=48,
        timestamps_s=timestamps_s,
        points=points,
        visibility=visibility,
    )


def _sample_reps() -> list[RepMetrics]:
    return [
        RepMetrics(
            rep=Rep(
                index=0,
                start_idx=0,
                bottom_idx=1,
                end_idx=2,
                start_s=0.0,
                bottom_s=0.5,
                end_s=1.0,
            ),
            values={
                "back_angle_deg": 12.0,
                "ascent_speed_mps": 1.0,
                "knee_forward_cm": math.nan,
            },
            issues=[],
            score=100,
        ),
        RepMetrics(
            rep=Rep(
                index=1,
                start_idx=2,
                bottom_idx=3,
                end_idx=4,
                start_s=1.0,
                bottom_s=1.5,
                end_s=2.0,
            ),
            values={"back_angle_deg": 20.0, "ascent_speed_mps": 0.8},
            issues=["rep 2: keep torso more upright"],
            score=70,
            penalties=[Penalty(rule_name="back_angle", points_lost=20, measured=50.0, target=35.0)],
        ),
    ]


@dataclass
class _FakeCapture:
    track: PoseTrack
    progress: list[tuple[float, str]] = field(default_factory=list)
    spans: list[overlay.RepSpan] = field(default_factory=list)
    chart_signal: NDArray[np.float64] | None = None
    chart_signal_set: bool = False
    target_fps: float | None = None


def _install_stage_fakes(
    monkeypatch: pytest.MonkeyPatch,
    rep_metrics: list[RepMetrics],
) -> _FakeCapture:
    track = _make_track()
    capture = _FakeCapture(track=track)

    def fake_probe_video(video_path: Path) -> ingest.VideoInfo:
        return ingest.VideoInfo(
            width_px=64,
            height_px=48,
            fps=30.0,
            duration_s=2.0,
            frame_count=60,
        )

    def fake_iter_frames(
        video_path: Path,
        target_fps: float,
    ) -> Iterator[tuple[float, NDArray[np.uint8]]]:
        capture.target_fps = target_fps
        yield 0.0, np.zeros((48, 64, 3), dtype=np.uint8)

    def fake_extract_pose(
        frames: Iterable[tuple[float, NDArray[np.uint8]]],
        model_path: Path,
        fps: float,
        width_px: int,
        height_px: int,
    ) -> PoseTrack:
        for _sample in frames:
            pass
        return track

    def fake_smooth_track(
        raw_track: PoseTrack,
        min_visibility: float = 0.5,
        window: int = 5,
    ) -> PoseTrack:
        return raw_track

    def fake_estimate_px_per_cm(raw_track: PoseTrack, height_cm: float = 170.0) -> float:
        return 2.0

    class _FakeExercise:
        name = "squat"
        rules = _SAMPLE_RULES

        def analyze(self, raw_track: PoseTrack, px_per_cm: float) -> list[RepMetrics]:
            return rep_metrics

        def signal(self, raw_track: PoseTrack) -> NDArray[np.float64]:
            return np.linspace(170.0, 90.0, raw_track.timestamps_s.shape[0], dtype=np.float64)

    def fake_get_exercise(name: str) -> Exercise:
        if name != "squat":
            raise ValueError(f"unexpected exercise: {name}")
        return _FakeExercise()

    def fake_detect_exercise(
        raw_track: PoseTrack,
        *,
        api_key: str | None,
        base_url: str,
        model: str,
        client: object | None = None,
    ) -> detect.Detection:
        raise AssertionError("detect_exercise must not be called for an override")

    def fake_render_overlay(
        video_path: Path,
        raw_track: PoseTrack,
        spans: list[overlay.RepSpan],
        output_path: Path,
        *,
        chart_signal: NDArray[np.float64] | None = None,
    ) -> None:
        capture.spans = spans
        capture.chart_signal = chart_signal
        capture.chart_signal_set = True
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"fake-overlay")

    monkeypatch.setattr(ingest, "probe_video", fake_probe_video)
    monkeypatch.setattr(ingest, "iter_frames", fake_iter_frames)
    monkeypatch.setattr(pose, "extract_pose", fake_extract_pose)
    monkeypatch.setattr(smooth, "smooth_track", fake_smooth_track)
    monkeypatch.setattr(calibrate, "estimate_px_per_cm", fake_estimate_px_per_cm)
    monkeypatch.setattr(exercises, "get_exercise", fake_get_exercise)
    monkeypatch.setattr(overlay, "render_overlay", fake_render_overlay)
    monkeypatch.setattr(detect, "detect_exercise", fake_detect_exercise)
    return capture


def test_analyze_video_writes_artifacts_and_merges_grade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = _install_stage_fakes(monkeypatch, _sample_reps())
    graded_metrics: list[dict[str, object]] = []

    def fake_grade_set(
        metrics: dict[str, object],
        *,
        api_key: str,
        base_url: str,
        model: str,
    ) -> SetGrade:
        graded_metrics.append(metrics)
        return SetGrade(
            score=88,
            summary="strong set",
            strengths=["good depth"],
            issues=["keep chest up"],
            coaching=["brace harder each rep"],
            reps=[
                RepFeedback(
                    rep_index=0,
                    score=95,
                    issues=["brace harder"],
                    timestamp_s=0.4,
                    coaching="keep ribs down and brace before the descent",
                ),
            ],
        )

    monkeypatch.setattr(grading, "grade_set", fake_grade_set)
    progress: list[tuple[float, str]] = []

    def record_progress(fraction: float, stage: str) -> None:
        progress.append((fraction, stage))

    job_dir = tmp_path / JOB_DIR_NAME
    analysis.analyze_video(
        tmp_path / "squat.mp4",
        job_dir,
        exercise_name="squat",
        model_path=tmp_path / "model.task",
        api_key="test-key",
        base_url="https://llm.example.test/v1",
        model="test-model",
        on_progress=record_progress,
    )

    assert (job_dir / "landmarks.json").is_file()
    assert (job_dir / "metrics.json").is_file()
    assert (job_dir / "grade.json").is_file()
    assert (job_dir / "overlay.mp4").read_bytes() == b"fake-overlay"

    metrics_payload: dict[str, object] = json.loads(
        (job_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert set(metrics_payload) == {
        "exercise",
        "detected_exercise",
        "detection_confidence",
        "detection_reason",
        "px_per_cm",
        "scoring",
        "reps",
        "speed_drop_pct",
        "rep_scores",
    }
    assert metrics_payload["exercise"] == "squat"
    assert metrics_payload["detected_exercise"] == "squat"
    assert metrics_payload["detection_confidence"] == 1.0
    assert metrics_payload["detection_reason"] is None
    assert metrics_payload["px_per_cm"] == 2.0
    assert metrics_payload["scoring"] == _SAMPLE_SCORING
    assert metrics_payload["speed_drop_pct"] == pytest.approx(20.0)
    assert metrics_payload["rep_scores"] == [100, 70]
    assert metrics_payload["reps"] == [
        {
            "index": 0,
            "start_s": 0.0,
            "bottom_s": 0.5,
            "end_s": 1.0,
            "score": 100,
            "issues": [],
            "penalties": [],
            "values": {
                "back_angle_deg": 12.0,
                "ascent_speed_mps": 1.0,
                "knee_forward_cm": None,
            },
        },
        {
            "index": 1,
            "start_s": 1.0,
            "bottom_s": 1.5,
            "end_s": 2.0,
            "score": 70,
            "issues": ["rep 2: keep torso more upright"],
            "penalties": [
                {
                    "rule_name": "back_angle",
                    "points_lost": 20,
                    "measured": 50.0,
                    "target": 35.0,
                }
            ],
            "values": {"back_angle_deg": 20.0, "ascent_speed_mps": 0.8},
        },
    ]
    assert graded_metrics == [metrics_payload]

    grade_payload: dict[str, object] = json.loads(
        (job_dir / "grade.json").read_text(encoding="utf-8")
    )
    assert set(grade_payload) == {
        "score",
        "summary",
        "strengths",
        "issues",
        "coaching",
        "scoring",
        "exercise",
        "detected_exercise",
        "detection_confidence",
        "detection_reason",
        "reps",
    }
    assert grade_payload["score"] == 88
    assert grade_payload["summary"] == "strong set"
    assert grade_payload["strengths"] == ["good depth"]
    assert grade_payload["issues"] == ["keep chest up"]
    assert grade_payload["coaching"] == ["brace harder each rep"]
    assert grade_payload["scoring"] == _SAMPLE_SCORING
    assert grade_payload["exercise"] == "squat"
    assert grade_payload["detected_exercise"] == "squat"
    assert grade_payload["detection_confidence"] == 1.0
    assert grade_payload["detection_reason"] is None
    assert grade_payload["reps"] == [
        {
            "index": 0,
            "score": 95,
            "issues": ["brace harder"],
            "timestamp_s": 0.4,
            "start_s": 0.0,
            "end_s": 1.0,
            "coaching": "keep ribs down and brace before the descent",
            "penalties": [],
        },
        {
            "index": 1,
            "score": 70,
            "issues": ["rep 2: keep torso more upright"],
            "timestamp_s": 1.5,
            "start_s": 1.0,
            "end_s": 2.0,
            "coaching": "",
            "penalties": [
                {
                    "rule_name": "back_angle",
                    "points_lost": 20,
                    "measured": 50.0,
                    "target": 35.0,
                }
            ],
        },
    ]
    raw_reps = grade_payload["reps"]
    assert isinstance(raw_reps, list)
    for raw_rep in raw_reps:
        assert isinstance(raw_rep, dict)
        assert set(raw_rep) == {
            "index",
            "score",
            "issues",
            "timestamp_s",
            "start_s",
            "end_s",
            "coaching",
            "penalties",
        }

    assert capture.target_fps == pytest.approx(15.0)
    assert capture.spans == [
        overlay.RepSpan(index=0, start_s=0.0, end_s=1.0, score=100),
        overlay.RepSpan(index=1, start_s=1.0, end_s=2.0, score=70),
    ]
    assert capture.chart_signal is not None
    assert capture.chart_signal == pytest.approx([170.0, 150.0, 130.0, 110.0, 90.0])
    assert capture.chart_signal_set
    fractions = [fraction for fraction, _stage in progress]
    assert fractions == sorted(fractions)
    assert fractions[0] == 0.0
    assert fractions[-1] == 1.0
    assert [stage for _fraction, stage in progress] == [
        "probe+decode",
        "pose",
        "smooth",
        "calibrate",
        "exercise.analyze",
        "grade",
        "overlay",
        "done",
    ]


@pytest.mark.parametrize("api_key", [None, ""])
def test_analyze_video_uses_fallback_grade_without_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    api_key: str | None,
) -> None:
    _install_stage_fakes(monkeypatch, _sample_reps())

    def fail_grade_set(
        metrics: dict[str, object],
        *,
        api_key: str,
        base_url: str,
        model: str,
    ) -> SetGrade:
        raise AssertionError("grade_set must not be called without an api key")

    monkeypatch.setattr(grading, "grade_set", fail_grade_set)
    job_dir = tmp_path / JOB_DIR_NAME

    with caplog.at_level(logging.WARNING):
        analysis.analyze_video(
            tmp_path / "squat.mp4",
            job_dir,
            exercise_name="squat",
            model_path=tmp_path / "model.task",
            api_key=api_key,
            base_url="https://llm.example.test/v1",
            model="test-model",
        )

    grade_payload: dict[str, object] = json.loads(
        (job_dir / "grade.json").read_text(encoding="utf-8")
    )
    assert set(grade_payload) == {
        "score",
        "summary",
        "strengths",
        "issues",
        "coaching",
        "scoring",
        "exercise",
        "detected_exercise",
        "detection_confidence",
        "detection_reason",
        "reps",
    }
    assert grade_payload["score"] == 85
    assert grade_payload["summary"] == (
        "fallback grade: 2 reps averaged 85; issues: rep 2: keep torso more upright"
    )
    assert grade_payload["issues"] == ["rep 2: keep torso more upright"]
    assert grade_payload["scoring"] == _SAMPLE_SCORING
    raw_coaching = grade_payload["coaching"]
    assert isinstance(raw_coaching, list)
    assert 3 <= len(raw_coaching) <= 5
    assert any("fix back angle" in action for action in raw_coaching if isinstance(action, str))
    assert grade_payload["reps"] == [
        {
            "index": 0,
            "score": 100,
            "issues": [],
            "timestamp_s": 0.0,
            "start_s": 0.0,
            "end_s": 1.0,
            "coaching": (
                "clean rep scored 100/100 with every rule passed. "
                "Good: back angle 12 deg (target at most 35 deg)."
            ),
            "penalties": [],
        },
        {
            "index": 1,
            "score": 70,
            "issues": ["rep 2: keep torso more upright"],
            "timestamp_s": 0.0,
            "start_s": 1.0,
            "end_s": 2.0,
            "coaching": (
                "lost 20 pts: back angle (measured 50 deg; target at most 35 deg, -20 pts). "
                "Fix it: keep torso more upright."
            ),
            "penalties": [
                {
                    "rule_name": "back_angle",
                    "points_lost": 20,
                    "measured": 50.0,
                    "target": 35.0,
                }
            ],
        },
    ]
    assert "fallback" in caplog.text.lower()


def test_analyze_video_falls_back_when_grading_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install_stage_fakes(monkeypatch, _sample_reps())

    def failing_grade_set(
        metrics: dict[str, object],
        *,
        api_key: str,
        base_url: str,
        model: str,
    ) -> SetGrade:
        raise GradingError("service unavailable")

    monkeypatch.setattr(grading, "grade_set", failing_grade_set)
    job_dir = tmp_path / JOB_DIR_NAME

    with caplog.at_level(logging.WARNING):
        analysis.analyze_video(
            tmp_path / "squat.mp4",
            job_dir,
            exercise_name="squat",
            model_path=tmp_path / "model.task",
            api_key="test-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
        )

    grade_payload: dict[str, object] = json.loads(
        (job_dir / "grade.json").read_text(encoding="utf-8")
    )
    assert grade_payload["score"] == 85
    assert "service unavailable" in caplog.text
    assert "fallback" in caplog.text.lower()


def test_analyze_video_raises_when_no_reps_found(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stage_fakes(monkeypatch, [])
    job_dir = tmp_path / JOB_DIR_NAME

    with pytest.raises(ValueError, match=r"no reps.*camera angle and exercise choice"):
        analysis.analyze_video(
            tmp_path / "squat.mp4",
            job_dir,
            exercise_name="squat",
            model_path=tmp_path / "model.task",
            api_key=None,
            base_url="https://llm.example.test/v1",
            model="test-model",
        )

    assert not (job_dir / "metrics.json").exists()
    assert not (job_dir / "grade.json").exists()
    assert not (job_dir / "overlay.mp4").exists()


def test_analyze_video_speed_drop_is_null_without_speed_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reps = [
        RepMetrics(
            rep=Rep(
                index=0,
                start_idx=0,
                bottom_idx=1,
                end_idx=2,
                start_s=0.0,
                bottom_s=0.5,
                end_s=1.0,
            ),
            values={"min_knee_angle_deg": 90.0},
            issues=[],
            score=100,
        ),
        RepMetrics(
            rep=Rep(
                index=1,
                start_idx=2,
                bottom_idx=3,
                end_idx=4,
                start_s=1.0,
                bottom_s=1.5,
                end_s=2.0,
            ),
            values={"min_knee_angle_deg": 95.0},
            issues=[],
            score=90,
        ),
    ]
    _install_stage_fakes(monkeypatch, reps)

    def fake_grade_set(
        metrics: dict[str, object],
        *,
        api_key: str,
        base_url: str,
        model: str,
    ) -> SetGrade:
        return SetGrade(score=95, summary="ok", strengths=[], issues=[], reps=[])

    monkeypatch.setattr(grading, "grade_set", fake_grade_set)
    job_dir = tmp_path / JOB_DIR_NAME

    analysis.analyze_video(
        tmp_path / "squat.mp4",
        job_dir,
        exercise_name="squat",
        model_path=tmp_path / "model.task",
        api_key="test-key",
        base_url="https://llm.example.test/v1",
        model="test-model",
    )

    metrics_payload: dict[str, object] = json.loads(
        (job_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics_payload["speed_drop_pct"] is None


def test_analyze_video_auto_detects_exercise_when_not_given(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = _install_stage_fakes(monkeypatch, _sample_reps())
    detect_calls: list[dict[str, object]] = []

    def fake_detect_exercise(
        track: PoseTrack,
        *,
        api_key: str | None,
        base_url: str,
        model: str,
        client: object | None = None,
    ) -> detect.Detection:
        detect_calls.append(
            {
                "track": track,
                "api_key": api_key,
                "base_url": base_url,
                "model": model,
            }
        )
        return detect.Detection(
            name="squat",
            confidence=0.82,
            reason="knees and hips cycle while the torso stays upright",
        )

    monkeypatch.setattr(detect, "detect_exercise", fake_detect_exercise)

    def fake_grade_set(
        metrics: dict[str, object],
        *,
        api_key: str,
        base_url: str,
        model: str,
    ) -> SetGrade:
        return SetGrade(score=90, summary="ok", strengths=[], issues=[], reps=[])

    monkeypatch.setattr(grading, "grade_set", fake_grade_set)
    progress: list[tuple[float, str]] = []

    def record_progress(fraction: float, stage: str) -> None:
        progress.append((fraction, stage))

    job_dir = tmp_path / JOB_DIR_NAME
    analysis.analyze_video(
        tmp_path / "clip.mp4",
        job_dir,
        model_path=tmp_path / "model.task",
        api_key="test-key",
        base_url="https://llm.example.test/v1",
        model="test-model",
        on_progress=record_progress,
    )

    assert len(detect_calls) == 1
    assert detect_calls[0]["track"] is capture.track
    assert detect_calls[0]["api_key"] == "test-key"
    assert detect_calls[0]["base_url"] == "https://llm.example.test/v1"
    assert detect_calls[0]["model"] == "test-model"
    metrics_payload: dict[str, object] = json.loads(
        (job_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics_payload["exercise"] == "squat"
    assert metrics_payload["detected_exercise"] == "squat"
    assert metrics_payload["detection_confidence"] == pytest.approx(0.82)
    assert metrics_payload["detection_reason"] == (
        "knees and hips cycle while the torso stays upright"
    )
    grade_payload: dict[str, object] = json.loads(
        (job_dir / "grade.json").read_text(encoding="utf-8")
    )
    assert grade_payload["exercise"] == "squat"
    assert grade_payload["detected_exercise"] == "squat"
    assert grade_payload["detection_confidence"] == pytest.approx(0.82)
    assert grade_payload["detection_reason"] == (
        "knees and hips cycle while the torso stays upright"
    )
    fractions = [fraction for fraction, _stage in progress]
    assert fractions == sorted(fractions)
    assert [stage for _fraction, stage in progress] == [
        "probe+decode",
        "pose",
        "smooth",
        "detect",
        "calibrate",
        "exercise.analyze",
        "grade",
        "overlay",
        "done",
    ]


def test_analyze_video_override_skips_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stage_fakes(monkeypatch, _sample_reps())
    detect_calls: list[PoseTrack] = []

    def fake_detect_exercise(
        track: PoseTrack,
        *,
        api_key: str | None,
        base_url: str,
        model: str,
        client: object | None = None,
    ) -> detect.Detection:
        detect_calls.append(track)
        return detect.Detection(
            name="pullup",
            confidence=0.4,
            reason="elbows cycle with wrists overhead",
        )

    monkeypatch.setattr(detect, "detect_exercise", fake_detect_exercise)
    job_dir = tmp_path / JOB_DIR_NAME
    analysis.analyze_video(
        tmp_path / "clip.mp4",
        job_dir,
        exercise_name="squat",
        model_path=tmp_path / "model.task",
        api_key=None,
        base_url="https://llm.example.test/v1",
        model="test-model",
    )

    assert detect_calls == []
    metrics_payload: dict[str, object] = json.loads(
        (job_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics_payload["exercise"] == "squat"
    assert metrics_payload["detected_exercise"] == "squat"
    assert metrics_payload["detection_confidence"] == 1.0
    assert metrics_payload["detection_reason"] is None


def test_analyze_video_propagates_detection_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stage_fakes(monkeypatch, _sample_reps())

    def failing_detect(
        track: PoseTrack,
        *,
        api_key: str | None,
        base_url: str,
        model: str,
        client: object | None = None,
    ) -> detect.Detection:
        raise detect.DetectionError("could not tell which exercise this is")

    monkeypatch.setattr(detect, "detect_exercise", failing_detect)
    job_dir = tmp_path / JOB_DIR_NAME

    with pytest.raises(ValueError, match="could not tell which exercise this is"):
        analysis.analyze_video(
            tmp_path / "clip.mp4",
            job_dir,
            model_path=tmp_path / "model.task",
            api_key="test-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
        )

    assert not (job_dir / "metrics.json").exists()
    assert not (job_dir / "grade.json").exists()


def test_analyze_video_rejects_unknown_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_stage_fakes(monkeypatch, _sample_reps())
    job_dir = tmp_path / JOB_DIR_NAME

    with pytest.raises(ValueError, match="unexpected exercise: deadlift"):
        analysis.analyze_video(
            tmp_path / "clip.mp4",
            job_dir,
            exercise_name="deadlift",
            model_path=tmp_path / "model.task",
            api_key="test-key",
            base_url="https://llm.example.test/v1",
            model="test-model",
        )

    assert not (job_dir / "metrics.json").exists()
    assert not (job_dir / "grade.json").exists()


def test_exercise_registry_lists_and_returns_implementations() -> None:
    assert exercises.EXERCISE_NAMES == ("squat", "pushup", "pullup")
    assert exercises.get_exercise("squat").name == "squat"
    assert exercises.get_exercise("pushup").name == "pushup"
    assert exercises.get_exercise("pullup").name == "pullup"


def test_exercise_registry_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="squat, pushup, pullup"):
        exercises.get_exercise("deadlift")

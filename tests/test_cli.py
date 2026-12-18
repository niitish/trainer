"""tests for the trainer cli entry point."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import SecretStr

import trainer
from app.core.config import Settings
from pipeline import analysis


@dataclass(frozen=True)
class _AnalysisCall:
    video_path: Path
    exercise_name: str
    job_dir: Path
    model_path: Path
    api_key: str | None
    base_url: str
    model: str
    progress: list[tuple[float, str]]


def _fake_settings(tmp_path: Path, *, api_key: str | None = "test-key") -> Settings:
    return Settings(
        jobs_dir=tmp_path / "jobs",
        pose_model_path=tmp_path / "pose.task",
        opencode_api_key=SecretStr(api_key) if api_key is not None else None,
        opencode_base_url="https://llm.example.test/v1",
        opencode_model="test-model",
    )


def _install_fake_analysis(monkeypatch: pytest.MonkeyPatch) -> list[_AnalysisCall]:
    calls: list[_AnalysisCall] = []

    def fake_analyze_video(
        video_path: Path,
        exercise_name: str,
        job_dir: Path,
        *,
        model_path: Path,
        api_key: str | None,
        base_url: str,
        model: str,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> None:
        progress: list[tuple[float, str]] = []
        if on_progress is not None:
            on_progress(0.0, "probe+decode")
            progress.append((0.0, "probe+decode"))
            on_progress(0.5, "pose")
            progress.append((0.5, "pose"))
            on_progress(1.0, "done")
            progress.append((1.0, "done"))
        calls.append(
            _AnalysisCall(
                video_path=video_path,
                exercise_name=exercise_name,
                job_dir=job_dir,
                model_path=model_path,
                api_key=api_key,
                base_url=base_url,
                model=model,
                progress=progress,
            )
        )
        job_dir.mkdir(parents=True, exist_ok=True)
        grade: dict[str, object] = {
            "score": 88,
            "summary": "solid set",
            "strengths": ["good depth"],
            "issues": ["keep chest up"],
            "coaching": ["brace harder before each rep", "keep the 1.6 s tempo"],
            "scoring": {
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
            },
            "reps": [
                {
                    "index": 0,
                    "score": 95,
                    "issues": [],
                    "timestamp_s": 0.4,
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "coaching": "good depth and tempo on this rep",
                    "penalties": [],
                },
                {
                    "index": 1,
                    "score": 72,
                    "issues": ["rep 2: keep torso more upright"],
                    "timestamp_s": 1.5,
                    "start_s": 1.0,
                    "end_s": 2.0,
                    "coaching": "keep the chest up through the bottom",
                    "penalties": [],
                },
            ],
        }
        (job_dir / "grade.json").write_text(json.dumps(grade), encoding="utf-8")

    monkeypatch.setattr(analysis, "analyze_video", fake_analyze_video)
    return calls


def test_cli_guesses_exercise_and_uses_default_out_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video_path = tmp_path / "my-squat-clip.mp4"
    video_path.write_bytes(b"fake-video")
    monkeypatch.setattr(trainer, "get_settings", lambda: _fake_settings(tmp_path))
    calls = _install_fake_analysis(monkeypatch)

    exit_code = trainer.main([str(video_path)])

    assert exit_code == 0
    assert len(calls) == 1
    call = calls[0]
    assert call.video_path == video_path
    assert call.exercise_name == "squat"
    assert call.job_dir == tmp_path / "jobs" / "cli-my-squat-clip"
    assert call.model_path == tmp_path / "pose.task"
    assert call.api_key == "test-key"
    assert call.base_url == "https://llm.example.test/v1"
    assert call.model == "test-model"
    assert call.progress == [
        (0.0, "probe+decode"),
        (0.5, "pose"),
        (1.0, "done"),
    ]
    output = capsys.readouterr().out
    assert "probe+decode" in output
    assert "Score: 88/100" in output
    assert "Summary: solid set" in output
    assert "brace harder before each rep" in output
    assert "Score map:" in output
    assert "back_angle" in output
    assert "<= 35 deg" in output
    assert "-20" in output
    assert output.index("Score map:") < output.index("Rep 1:")
    assert "Rep 1: 95/100" in output
    assert "Rep 2: 72/100" in output
    assert "keep torso more upright" in output
    assert "coaching: good depth and tempo on this rep" in output
    assert "coaching: keep the chest up through the bottom" in output


def test_cli_uses_explicit_exercise_and_out_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"fake-video")
    out_dir = tmp_path / "custom-out"
    monkeypatch.setattr(trainer, "get_settings", lambda: _fake_settings(tmp_path))
    calls = _install_fake_analysis(monkeypatch)

    exit_code = trainer.main([str(video_path), "--exercise", "pushup", "--out", str(out_dir)])

    assert exit_code == 0
    assert len(calls) == 1
    assert calls[0].exercise_name == "pushup"
    assert calls[0].job_dir == out_dir
    assert out_dir.is_dir()
    assert "Score: 88/100" in capsys.readouterr().out


def test_cli_errors_when_exercise_cannot_be_guessed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video_path = tmp_path / "workout.mp4"
    video_path.write_bytes(b"fake-video")
    monkeypatch.setattr(trainer, "get_settings", lambda: _fake_settings(tmp_path))
    calls = _install_fake_analysis(monkeypatch)

    exit_code = trainer.main([str(video_path)])

    assert exit_code == 2
    assert calls == []
    output = capsys.readouterr().out
    assert "--exercise" in output
    assert "squat, pushup, pullup" in output


def test_cli_errors_when_video_is_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = trainer.main([str(tmp_path / "squat.mp4")])

    assert exit_code == 1
    assert "video not found" in capsys.readouterr().out


def test_cli_returns_error_when_analysis_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video_path = tmp_path / "squat.mp4"
    video_path.write_bytes(b"fake-video")
    monkeypatch.setattr(trainer, "get_settings", lambda: _fake_settings(tmp_path))

    def failing_analyze_video(
        video_path: Path,
        exercise_name: str,
        job_dir: Path,
        *,
        model_path: Path,
        api_key: str | None,
        base_url: str,
        model: str,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> None:
        raise ValueError("no reps found")

    monkeypatch.setattr(analysis, "analyze_video", failing_analyze_video)

    exit_code = trainer.main([str(video_path)])

    assert exit_code == 1
    assert "no reps found" in capsys.readouterr().out


def test_cli_parser_accepts_expected_arguments() -> None:
    args = trainer.build_parser().parse_args(
        ["clip.mp4", "--exercise", "pullup", "--out", "out-dir"]
    )

    assert args.video == Path("clip.mp4")
    assert args.exercise == "pullup"
    assert args.out == Path("out-dir")

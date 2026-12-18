"""tests for job storage, validation and background execution."""

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.services.jobs import (
    AnalyzeVideo,
    InvalidUploadError,
    JobNotFoundError,
    UnknownExerciseError,
    create_job,
    get_job,
    get_overlay_path,
    run_job,
)
from pipeline import detect, ingest
from pipeline.ingest import VideoInfo

SAMPLE_GRADE: dict[str, object] = {
    "score": 88,
    "summary": "solid set",
    "detected_exercise": "pushup",
    "detection_confidence": 1.0,
    "strengths": ["good depth"],
    "issues": [],
    "reps": [
        {
            "index": 1,
            "score": 88,
            "issues": [],
            "timestamp_s": 0.5,
            "start_s": 0.0,
            "end_s": 1.0,
        }
    ],
}


def _read_json(path: Path) -> dict[str, object]:
    payload: object = json.loads(path.read_text(encoding="utf-8"))
    return cast(dict[str, object], payload)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        jobs_dir=tmp_path / "jobs",
        pose_model_path=tmp_path / "pose.task",
        opencode_api_key=SecretStr("test-key"),
        opencode_base_url="https://example.test/v1",
        opencode_model="test-model",
    )


@pytest.fixture
def valid_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_probe(video_path: Path) -> VideoInfo:
        if not video_path.is_file():
            raise ValueError(f"missing video: {video_path}")
        return VideoInfo(width_px=64, height_px=48, fps=10.0, duration_s=1.0, frame_count=10)

    monkeypatch.setattr(ingest, "probe_video", fake_probe)


def _make_fake_analyze(
    calls: list[dict[str, object]],
    *,
    observed_metadata: list[dict[str, object]] | None = None,
    error: Exception | None = None,
) -> AnalyzeVideo:
    def fake_analyze(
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
        calls.append(
            {
                "video_path": video_path,
                "exercise_name": exercise_name,
                "job_dir": job_dir,
                "model_path": model_path,
                "api_key": api_key,
                "base_url": base_url,
                "model": model,
            }
        )
        if on_progress is not None:
            on_progress(0.5, "grading")
        if observed_metadata is not None:
            observed_metadata.append(_read_json(job_dir / "job.json"))
        if error is not None:
            raise error
        (job_dir / "grade.json").write_text(json.dumps(SAMPLE_GRADE), encoding="utf-8")
        (job_dir / "overlay.mp4").write_bytes(b"overlay bytes")

    return fake_analyze


def test_create_job_writes_generated_input_and_queued_metadata(
    valid_probe: None,
    settings: Settings,
) -> None:
    job_id = create_job(b"video bytes", "squat", settings)
    assert len(job_id) == 32
    assert all(character in "0123456789abcdef" for character in job_id)
    job_dir = settings.jobs_dir / job_id
    assert (job_dir / "input.mp4").read_bytes() == b"video bytes"
    assert _read_json(job_dir / "job.json") == {
        "status": "queued",
        "progress": 0.0,
        "stage": "queued",
        "error": None,
        "exercise": "squat",
        "detected_exercise": None,
        "detection_confidence": None,
    }


def test_create_job_rejects_invalid_upload_and_deletes_dir(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
) -> None:
    def fake_probe(video_path: Path) -> VideoInfo:
        raise ValueError(f"not decodable: {video_path}")

    monkeypatch.setattr(ingest, "probe_video", fake_probe)
    with pytest.raises(InvalidUploadError):
        create_job(b"junk", "squat", settings)
    assert list(settings.jobs_dir.iterdir()) == []


def test_create_job_rejects_unknown_exercise(valid_probe: None, settings: Settings) -> None:
    with pytest.raises(UnknownExerciseError):
        create_job(b"video bytes", "bench", settings)
    assert not settings.jobs_dir.exists()


def test_create_job_accepts_missing_exercise_override(
    valid_probe: None,
    settings: Settings,
) -> None:
    job_id = create_job(b"video bytes", None, settings)
    metadata = _read_json(settings.jobs_dir / job_id / "job.json")
    assert metadata["exercise"] is None
    assert metadata["detected_exercise"] is None
    assert metadata["detection_confidence"] is None


def test_get_job_returns_queued_state_without_result(
    valid_probe: None,
    settings: Settings,
) -> None:
    job_id = create_job(b"video bytes", "pushup", settings)
    snapshot = get_job(job_id, settings)
    assert snapshot.status == "queued"
    assert snapshot.progress == 0.0
    assert snapshot.exercise == "pushup"
    assert snapshot.detected_exercise is None
    assert snapshot.detection_confidence is None
    assert snapshot.result is None


def test_get_job_reads_old_metadata_with_string_exercise(
    valid_probe: None,
    settings: Settings,
) -> None:
    job_id = "a" * 32
    job_dir = settings.jobs_dir / job_id
    job_dir.mkdir(parents=True)
    old_metadata: dict[str, object] = {
        "status": "queued",
        "progress": 0.0,
        "stage": "queued",
        "error": None,
        "exercise": "squat",
    }
    (job_dir / "job.json").write_text(json.dumps(old_metadata), encoding="utf-8")

    snapshot = get_job(job_id, settings)

    assert snapshot.status == "queued"
    assert snapshot.exercise == "squat"
    assert snapshot.detected_exercise is None
    assert snapshot.detection_confidence is None


def test_get_job_rejects_unknown_and_non_hex_ids(settings: Settings) -> None:
    with pytest.raises(JobNotFoundError):
        get_job("../escape", settings)
    with pytest.raises(JobNotFoundError):
        get_job("0" * 32, settings)


def test_run_job_records_progress_and_finishes(valid_probe: None, settings: Settings) -> None:
    job_id = create_job(b"video bytes", "pushup", settings)
    calls: list[dict[str, object]] = []
    observed_metadata: list[dict[str, object]] = []
    fake_analyze = _make_fake_analyze(calls, observed_metadata=observed_metadata)
    run_job(job_id, settings, analyze=fake_analyze)

    assert observed_metadata[0]["status"] == "processing"
    assert observed_metadata[0]["progress"] == 0.5
    assert observed_metadata[0]["stage"] == "grading"
    metadata = _read_json(settings.jobs_dir / job_id / "job.json")
    assert metadata["status"] == "done"
    assert metadata["progress"] == 1.0
    assert metadata["error"] is None
    assert metadata["detected_exercise"] == "pushup"
    assert metadata["detection_confidence"] == 1.0
    snapshot = get_job(job_id, settings)
    assert snapshot.status == "done"
    assert snapshot.exercise == "pushup"
    assert snapshot.detected_exercise == "pushup"
    assert snapshot.detection_confidence == 1.0
    assert snapshot.result == SAMPLE_GRADE

    job_dir = settings.jobs_dir / job_id
    assert calls[0]["video_path"] == job_dir / "input.mp4"
    assert calls[0]["exercise_name"] == "pushup"
    assert calls[0]["job_dir"] == job_dir
    assert calls[0]["model_path"] == settings.pose_model_path
    assert calls[0]["api_key"] == "test-key"
    assert calls[0]["base_url"] == settings.opencode_base_url
    assert calls[0]["model"] == settings.opencode_model


def test_run_job_auto_detect_records_detected_exercise(
    valid_probe: None,
    settings: Settings,
) -> None:
    job_id = create_job(b"video bytes", None, settings)
    calls: list[dict[str, object]] = []

    def fake_analyze(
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
        calls.append({"exercise_name": exercise_name})
        grade: dict[str, object] = {
            **SAMPLE_GRADE,
            "detected_exercise": "pullup",
            "detection_confidence": 0.82,
        }
        (job_dir / "grade.json").write_text(json.dumps(grade), encoding="utf-8")

    run_job(job_id, settings, analyze=fake_analyze)

    assert calls == [{"exercise_name": None}]
    metadata = _read_json(settings.jobs_dir / job_id / "job.json")
    assert metadata["exercise"] is None
    assert metadata["detected_exercise"] == "pullup"
    assert metadata["detection_confidence"] == 0.82
    snapshot = get_job(job_id, settings)
    assert snapshot.exercise is None
    assert snapshot.detected_exercise == "pullup"
    assert snapshot.detection_confidence == 0.82


def test_run_job_records_detection_failure(
    valid_probe: None,
    settings: Settings,
) -> None:
    job_id = create_job(b"video bytes", None, settings)
    calls: list[dict[str, object]] = []
    fake_analyze = _make_fake_analyze(
        calls,
        error=detect.DetectionError("could not tell which exercise this is"),
    )

    run_job(job_id, settings, analyze=fake_analyze)

    metadata = _read_json(settings.jobs_dir / job_id / "job.json")
    assert metadata["status"] == "failed"
    assert metadata["stage"] == "failed"
    assert metadata["error"] == "could not process video"
    snapshot = get_job(job_id, settings)
    assert snapshot.status == "failed"
    assert snapshot.error == "could not process video"
    assert snapshot.result is None


def test_run_job_records_safe_failure_and_logs(
    valid_probe: None,
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job_id = create_job(b"video bytes", "pullup", settings)
    calls: list[dict[str, object]] = []
    fake_analyze = _make_fake_analyze(
        calls,
        error=RuntimeError("boom /tmp/secret Traceback"),
    )
    with caplog.at_level(logging.ERROR, logger="app.services.jobs"):
        run_job(job_id, settings, analyze=fake_analyze)

    metadata = _read_json(settings.jobs_dir / job_id / "job.json")
    assert metadata["status"] == "failed"
    error_text = metadata["error"]
    assert isinstance(error_text, str)
    assert error_text == "analysis failed"
    assert "/" not in error_text
    assert "Traceback" not in error_text
    assert job_id in caplog.text
    snapshot = get_job(job_id, settings)
    assert snapshot.status == "failed"
    assert snapshot.result is None


def test_get_overlay_path_returns_file_once_written(
    valid_probe: None,
    settings: Settings,
) -> None:
    job_id = create_job(b"video bytes", "squat", settings)
    with pytest.raises(JobNotFoundError):
        get_overlay_path(job_id, settings)
    overlay_path = settings.jobs_dir / job_id / "overlay.mp4"
    overlay_path.write_bytes(b"overlay bytes")
    assert get_overlay_path(job_id, settings) == overlay_path

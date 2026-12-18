"""api tests for job upload, polling and overlay delivery."""

import functools
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings, get_settings
from app.main import app
from app.services import jobs as jobs_service
from pipeline import detect, ingest
from pipeline.ingest import VideoInfo

SAMPLE_GRADE: dict[str, object] = {
    "score": 88,
    "summary": "solid set",
    "strengths": ["good depth"],
    "issues": [],
    "coaching": [],
    "scoring": {"max_score": 100, "rules": []},
    "reps": [
        {
            "index": 1,
            "score": 88,
            "issues": [],
            "timestamp_s": 0.5,
            "start_s": 0.0,
            "end_s": 1.0,
            "coaching": "",
            "penalties": [],
        }
    ],
}


def _read_json(path: Path) -> dict[str, object]:
    payload: object = json.loads(path.read_text(encoding="utf-8"))
    return cast(dict[str, object], payload)


@pytest.fixture
def api_settings(tmp_path: Path) -> Iterator[Settings]:
    settings = Settings(
        jobs_dir=tmp_path / "jobs",
        pose_model_path=tmp_path / "pose.task",
        opencode_api_key=SecretStr("test-key"),
        opencode_base_url="https://example.test/v1",
        opencode_model="test-model",
    )

    def override_settings() -> Settings:
        return settings

    app.dependency_overrides[get_settings] = override_settings
    try:
        yield settings
    finally:
        app.dependency_overrides.pop(get_settings, None)


@pytest.fixture
def valid_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_probe(video_path: Path) -> VideoInfo:
        if not video_path.is_file():
            raise ValueError(f"missing video: {video_path}")
        return VideoInfo(width_px=64, height_px=48, fps=10.0, duration_s=1.0, frame_count=10)

    monkeypatch.setattr(ingest, "probe_video", fake_probe)


def _install_fake_analyze(
    monkeypatch: pytest.MonkeyPatch,
    *,
    error: Exception | None = None,
    observed_metadata: list[dict[str, object]] | None = None,
) -> None:
    real_run_job = jobs_service.run_job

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
        if on_progress is not None:
            on_progress(0.5, "grading")
        if observed_metadata is not None:
            observed_metadata.append(_read_json(job_dir / "job.json"))
        if error is not None:
            raise error
        grade: dict[str, object] = {
            **SAMPLE_GRADE,
            "detected_exercise": exercise_name if exercise_name is not None else "squat",
            "detection_confidence": 1.0 if exercise_name is not None else 0.82,
        }
        (job_dir / "grade.json").write_text(json.dumps(grade), encoding="utf-8")
        (job_dir / "overlay.mp4").write_bytes(b"overlay bytes")

    patched = functools.partial(real_run_job, analyze=fake_analyze)
    monkeypatch.setattr(jobs_service, "run_job", patched)


def test_post_job_returns_202_and_creates_input(
    client: TestClient,
    api_settings: Settings,
    valid_probe: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_analyze(monkeypatch)
    response = client.post(
        "/api/jobs",
        files={"file": ("workout.mp4", b"video bytes", "video/mp4")},
        data={"exercise": "squat"},
    )
    assert response.status_code == 202
    payload = response.json()
    assert list(payload.keys()) == ["job_id"]
    job_id = payload["job_id"]
    assert isinstance(job_id, str)
    assert len(job_id) == 32
    job_dir = api_settings.jobs_dir / job_id
    assert (job_dir / "input.mp4").read_bytes() == b"video bytes"
    assert not (job_dir / "workout.mp4").exists()


def test_post_job_rejects_unknown_exercise_with_422(
    client: TestClient,
    api_settings: Settings,
    valid_probe: None,
) -> None:
    response = client.post(
        "/api/jobs",
        files={"file": ("workout.mp4", b"video bytes", "video/mp4")},
        data={"exercise": "bench"},
    )
    assert response.status_code == 422
    assert "exercise" in response.json()["detail"]
    assert not api_settings.jobs_dir.exists()


def test_post_job_rejects_invalid_upload_with_400(
    client: TestClient,
    api_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_probe(video_path: Path) -> VideoInfo:
        raise ValueError(f"not decodable: {video_path}")

    monkeypatch.setattr(ingest, "probe_video", fake_probe)
    response = client.post(
        "/api/jobs",
        files={"file": ("workout.mp4", b"video bytes", "video/mp4")},
        data={"exercise": "squat"},
    )
    assert response.status_code == 400
    assert "decodable" in response.json()["detail"]
    assert list(api_settings.jobs_dir.iterdir()) == []


def test_get_job_returns_queued_state_with_null_result(
    client: TestClient,
    api_settings: Settings,
    valid_probe: None,
) -> None:
    job_id = jobs_service.create_job(b"video bytes", "pushup", api_settings)
    response = client.get(f"/api/jobs/{job_id}")
    assert response.status_code == 200
    assert response.json() == {
        "job_id": job_id,
        "status": "queued",
        "progress": 0.0,
        "stage": "queued",
        "error": None,
        "exercise": "pushup",
        "detected_exercise": None,
        "detection_confidence": None,
        "result": None,
    }


def test_post_job_without_exercise_auto_detects(
    client: TestClient,
    api_settings: Settings,
    valid_probe: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_analyze(monkeypatch)
    post_response = client.post(
        "/api/jobs",
        files={"file": ("workout.mp4", b"video bytes", "video/mp4")},
    )
    assert post_response.status_code == 202
    job_id = post_response.json()["job_id"]
    response = client.get(f"/api/jobs/{job_id}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "done"
    assert payload["exercise"] is None
    assert payload["detected_exercise"] == "squat"
    assert payload["detection_confidence"] == 0.82


def test_detection_failure_is_recorded_as_failed_job(
    client: TestClient,
    api_settings: Settings,
    valid_probe: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_analyze(
        monkeypatch,
        error=detect.DetectionError("could not tell which exercise this is"),
    )
    post_response = client.post(
        "/api/jobs",
        files={"file": ("workout.mp4", b"video bytes", "video/mp4")},
    )
    assert post_response.status_code == 202
    job_id = post_response.json()["job_id"]
    response = client.get(f"/api/jobs/{job_id}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "failed"
    assert payload["error"] == "could not process video"
    assert payload["result"] is None


def test_get_job_returns_result_after_background_analysis(
    client: TestClient,
    api_settings: Settings,
    valid_probe: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_metadata: list[dict[str, object]] = []
    _install_fake_analyze(monkeypatch, observed_metadata=observed_metadata)
    post_response = client.post(
        "/api/jobs",
        files={"file": ("workout.mp4", b"video bytes", "video/mp4")},
        data={"exercise": "pullup"},
    )
    job_id = post_response.json()["job_id"]
    assert observed_metadata[0]["status"] == "processing"
    assert observed_metadata[0]["progress"] == 0.5
    assert observed_metadata[0]["stage"] == "grading"
    response = client.get(f"/api/jobs/{job_id}")
    assert response.status_code == 200
    assert response.json() == {
        "job_id": job_id,
        "status": "done",
        "progress": 1.0,
        "stage": "done",
        "error": None,
        "exercise": "pullup",
        "detected_exercise": "pullup",
        "detection_confidence": 1.0,
        "result": SAMPLE_GRADE,
    }


def test_failed_job_returns_safe_error(
    client: TestClient,
    api_settings: Settings,
    valid_probe: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_analyze(monkeypatch, error=RuntimeError("boom /tmp/secret"))
    post_response = client.post(
        "/api/jobs",
        files={"file": ("workout.mp4", b"video bytes", "video/mp4")},
        data={"exercise": "squat"},
    )
    job_id = post_response.json()["job_id"]
    response = client.get(f"/api/jobs/{job_id}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "failed"
    assert payload["result"] is None
    assert payload["error"] == "analysis failed"


def test_get_job_returns_404_for_unknown_and_non_hex_ids(
    client: TestClient,
    api_settings: Settings,
) -> None:
    assert client.get(f"/api/jobs/{'0' * 32}").status_code == 404
    assert client.get("/api/jobs/not-a-hex-id").status_code == 404


def test_overlay_returns_404_until_file_exists_and_then_serves_video(
    client: TestClient,
    api_settings: Settings,
    valid_probe: None,
) -> None:
    job_id = jobs_service.create_job(b"video bytes", "squat", api_settings)
    before = client.get(f"/api/jobs/{job_id}/overlay")
    assert before.status_code == 404
    overlay_path = api_settings.jobs_dir / job_id / "overlay.mp4"
    overlay_path.write_bytes(b"overlay bytes")
    after = client.get(f"/api/jobs/{job_id}/overlay")
    assert after.status_code == 200
    assert after.content == b"overlay bytes"
    assert after.headers["content-type"] == "video/mp4"


def test_overlay_returns_404_for_unknown_job(
    client: TestClient,
    api_settings: Settings,
) -> None:
    response = client.get(f"/api/jobs/{'a' * 32}/overlay")
    assert response.status_code == 404

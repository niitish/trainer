"""job storage, validation and background analysis orchestration."""

import json
import logging
import re
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, cast
from uuid import uuid4

from app.core.config import Settings
from pipeline import ingest

logger = logging.getLogger(__name__)

ExerciseName = Literal["squat", "pushup", "pullup"]
JobStatus = Literal["queued", "processing", "done", "failed"]

EXERCISES: frozenset[str] = frozenset({"squat", "pushup", "pullup"})
INPUT_FILENAME = "input.mp4"
METADATA_FILENAME = "job.json"
GRADE_FILENAME = "grade.json"
OVERLAY_FILENAME = "overlay.mp4"

_JOB_ID_PATTERN = re.compile(r"[0-9a-f]+")
_JOB_STATUSES: frozenset[str] = frozenset({"queued", "processing", "done", "failed"})
_METADATA_LOCK = threading.Lock()


class JobNotFoundError(Exception):
    """raised when a job or one of its artifacts does not exist."""


class InvalidUploadError(Exception):
    """raised when an uploaded file is not a decodable video."""


class UnknownExerciseError(Exception):
    """raised when the requested exercise is not supported."""


class AnalyzeVideo(Protocol):
    """signature of the pipeline entry point that runs analysis for one job."""

    def __call__(
        self,
        video_path: Path,
        exercise_name: str,
        job_dir: Path,
        *,
        model_path: Path,
        api_key: str | None,
        base_url: str,
        model: str,
        on_progress: Callable[[float, str], None] | None = None,
    ) -> None: ...


@dataclass(frozen=True)
class JobRecord:
    """metadata persisted in a job's job.json file."""

    status: JobStatus
    progress: float
    stage: str
    error: str | None
    exercise: ExerciseName

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "progress": self.progress,
            "stage": self.stage,
            "error": self.error,
            "exercise": self.exercise,
        }


@dataclass(frozen=True)
class JobSnapshot:
    """public state of a job, with its parsed grade.json when finished."""

    job_id: str
    status: JobStatus
    progress: float
    stage: str
    error: str | None
    exercise: ExerciseName
    result: dict[str, object] | None


def _run_analysis(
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
    from pipeline.analysis import analyze_video

    analyze_video(
        video_path,
        exercise_name,
        job_dir,
        model_path=model_path,
        api_key=api_key,
        base_url=base_url,
        model=model,
        on_progress=on_progress,
    )


def _validate_exercise(exercise: str) -> ExerciseName:
    if exercise not in EXERCISES:
        raise UnknownExerciseError("exercise must be one of: squat, pushup, pullup")
    return cast(ExerciseName, exercise)


def _api_key(settings: Settings) -> str | None:
    secret = settings.opencode_api_key
    if secret is None:
        return None
    return secret.get_secret_value()


def _atomic_write_json(target_path: Path, payload: dict[str, object]) -> None:
    temp_path = target_path.with_name(f".{target_path.name}.{uuid4().hex}.tmp")
    try:
        temp_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(target_path)
    except OSError:
        temp_path.unlink(missing_ok=True)
        raise


def _write_metadata_file(job_dir: Path, record: JobRecord) -> None:
    _atomic_write_json(job_dir / METADATA_FILENAME, record.to_dict())


def _read_json_object(path: Path) -> dict[str, object]:
    raw_text = path.read_text(encoding="utf-8")
    payload: object = json.loads(raw_text)
    if not isinstance(payload, dict):
        raise ValueError("json root must be an object")
    return cast(dict[str, object], payload)


def _parse_record(payload: dict[str, object]) -> JobRecord:
    status_value = payload.get("status")
    if not isinstance(status_value, str) or status_value not in _JOB_STATUSES:
        raise ValueError("invalid status")
    progress_value = payload.get("progress")
    if isinstance(progress_value, bool) or not isinstance(progress_value, (int, float)):
        raise ValueError("invalid progress")
    stage_value = payload.get("stage")
    if not isinstance(stage_value, str):
        raise ValueError("invalid stage")
    error_value = payload.get("error")
    if error_value is not None and not isinstance(error_value, str):
        raise ValueError("invalid error")
    exercise_value = payload.get("exercise")
    if not isinstance(exercise_value, str) or exercise_value not in EXERCISES:
        raise ValueError("invalid exercise")
    return JobRecord(
        status=cast(JobStatus, status_value),
        progress=float(progress_value),
        stage=stage_value,
        error=error_value,
        exercise=cast(ExerciseName, exercise_value),
    )


def _read_metadata(job_dir: Path) -> JobRecord:
    try:
        payload = _read_json_object(job_dir / METADATA_FILENAME)
        return _parse_record(payload)
    except (OSError, ValueError) as exc:
        raise JobNotFoundError("job not found") from exc


def _update_metadata(job_dir: Path, updates: dict[str, object]) -> JobRecord:
    with _METADATA_LOCK:
        current = _read_metadata(job_dir)
        payload = current.to_dict()
        payload.update(updates)
        updated = _parse_record(payload)
        _write_metadata_file(job_dir, updated)
        return updated


def _validated_job_dir(job_id: str, settings: Settings) -> Path:
    if not _JOB_ID_PATTERN.fullmatch(job_id):
        raise JobNotFoundError("job not found")
    job_dir = settings.jobs_dir / job_id
    if not job_dir.is_dir():
        raise JobNotFoundError("job not found")
    return job_dir


def create_job(file_data: bytes, exercise: str, settings: Settings) -> str:
    """store an uploaded video, validate it and create queued metadata."""
    exercise_name = _validate_exercise(exercise)
    job_id = uuid4().hex
    job_dir = settings.jobs_dir / job_id
    job_dir.mkdir(parents=True)
    input_path = job_dir / INPUT_FILENAME
    record = JobRecord(
        status="queued",
        progress=0.0,
        stage="queued",
        error=None,
        exercise=exercise_name,
    )
    try:
        input_path.write_bytes(file_data)
        ingest.probe_video(input_path)
        _write_metadata_file(job_dir, record)
    except ValueError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise InvalidUploadError("uploaded file is not a decodable video") from exc
    except Exception:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    return job_id


def _failure_message(error: Exception) -> str:
    if isinstance(error, ValueError):
        return "could not process video"
    return "analysis failed"


def run_job(
    job_id: str,
    settings: Settings,
    *,
    analyze: AnalyzeVideo = _run_analysis,
) -> None:
    """run analysis for one queued job and record progress, result or failure."""
    job_dir = _validated_job_dir(job_id, settings)
    try:
        record = _read_metadata(job_dir)
        _update_metadata(
            job_dir,
            {"status": "processing", "progress": 0.0, "stage": "starting", "error": None},
        )

        def on_progress(progress: float, stage: str) -> None:
            _update_metadata(
                job_dir,
                {
                    "status": "processing",
                    "progress": progress,
                    "stage": stage,
                    "error": None,
                },
            )

        analyze(
            job_dir / INPUT_FILENAME,
            record.exercise,
            job_dir,
            model_path=settings.pose_model_path,
            api_key=_api_key(settings),
            base_url=settings.opencode_base_url,
            model=settings.opencode_model,
            on_progress=on_progress,
        )
        grade_path = job_dir / GRADE_FILENAME
        try:
            _read_json_object(grade_path)
        except (OSError, ValueError) as exc:
            raise RuntimeError("grade result was not written") from exc
        _update_metadata(
            job_dir,
            {"status": "done", "progress": 1.0, "stage": "done", "error": None},
        )
    except Exception as exc:
        logger.exception("job %s failed", job_id)
        message = _failure_message(exc)
        try:
            _update_metadata(
                job_dir,
                {"status": "failed", "stage": "failed", "error": message},
            )
        except Exception:
            logger.exception("job %s could not persist failure state", job_id)


def get_job(job_id: str, settings: Settings) -> JobSnapshot:
    """load the current state of a job and parse its grade when done."""
    job_dir = _validated_job_dir(job_id, settings)
    record = _read_metadata(job_dir)
    result: dict[str, object] | None = None
    if record.status == "done":
        try:
            result = _read_json_object(job_dir / GRADE_FILENAME)
        except (OSError, ValueError) as exc:
            raise RuntimeError("grade result is unavailable") from exc
    return JobSnapshot(
        job_id=job_id,
        status=record.status,
        progress=record.progress,
        stage=record.stage,
        error=record.error,
        exercise=record.exercise,
        result=result,
    )


def get_overlay_path(job_id: str, settings: Settings) -> Path:
    """return the overlay video path for a job, or raise when it is missing."""
    job_dir = _validated_job_dir(job_id, settings)
    overlay_path = job_dir / OVERLAY_FILENAME
    if not overlay_path.is_file():
        raise JobNotFoundError("overlay not found")
    return overlay_path


__all__ = [
    "EXERCISES",
    "AnalyzeVideo",
    "InvalidUploadError",
    "JobNotFoundError",
    "JobRecord",
    "JobSnapshot",
    "UnknownExerciseError",
    "create_job",
    "get_job",
    "get_overlay_path",
    "run_job",
]

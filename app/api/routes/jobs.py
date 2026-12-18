"""http endpoints for uploading videos and polling grading jobs."""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core.config import Settings, get_settings
from app.schemas.jobs import GradeResult, JobCreateResponse, JobResponse
from app.services import jobs as job_service
from app.services.jobs import InvalidUploadError, JobNotFoundError, UnknownExerciseError

router = APIRouter(tags=["jobs"])


@router.post("/jobs", status_code=202)
def create_job(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File()],
    settings: Annotated[Settings, Depends(get_settings)],
    exercise: Annotated[str | None, Form()] = None,
) -> JobCreateResponse:
    file_data = file.file.read()
    try:
        job_id = job_service.create_job(file_data, exercise, settings)
    except UnknownExerciseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except InvalidUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    background_tasks.add_task(job_service.run_job, job_id, settings)
    return JobCreateResponse(job_id=job_id)


@router.get("/jobs/{job_id}")
def get_job(
    job_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> JobResponse:
    try:
        snapshot = job_service.get_job(job_id, settings)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    result = GradeResult.model_validate(snapshot.result) if snapshot.result is not None else None
    return JobResponse(
        job_id=snapshot.job_id,
        status=snapshot.status,
        progress=snapshot.progress,
        stage=snapshot.stage,
        error=snapshot.error,
        exercise=snapshot.exercise,
        detected_exercise=snapshot.detected_exercise,
        detection_confidence=snapshot.detection_confidence,
        result=result,
    )


@router.get("/jobs/{job_id}/overlay")
def get_overlay(
    job_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
) -> FileResponse:
    try:
        overlay_path = job_service.get_overlay_path(job_id, settings)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(overlay_path, media_type="video/mp4")

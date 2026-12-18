"""request and response models for workout grading jobs."""

from typing import Literal

from pydantic import BaseModel, Field

ExerciseName = Literal["squat", "pushup", "pullup"]
JobStatus = Literal["queued", "processing", "done", "failed"]


class JobCreateResponse(BaseModel):
    """identifier returned when an upload is accepted for processing."""

    job_id: str


class RepGrade(BaseModel):
    """per-rep grading feedback parsed from grade.json."""

    index: int
    score: int
    issues: list[str] = Field(default_factory=list)
    timestamp_s: float
    start_s: float
    end_s: float


class GradeResult(BaseModel):
    """full set grade parsed from grade.json."""

    score: int
    summary: str
    strengths: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    reps: list[RepGrade] = Field(default_factory=list)


class JobResponse(BaseModel):
    """current state of one grading job."""

    job_id: str
    status: JobStatus
    progress: float
    stage: str
    error: str | None
    exercise: ExerciseName
    result: GradeResult | None

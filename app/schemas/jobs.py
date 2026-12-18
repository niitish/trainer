"""request and response models for workout grading jobs."""

from typing import Literal

from pydantic import BaseModel, Field

ExerciseName = Literal["squat", "pushup", "pullup"]
JobStatus = Literal["queued", "processing", "done", "failed"]
RuleComparison = Literal["min", "max"]


class ScoringRule(BaseModel):
    """one rule in a job's score map, parsed from grade.json."""

    name: str
    metric_key: str
    comparison: RuleComparison
    target: float
    unit: str
    penalty: int
    cue: str


class ScoringInfo(BaseModel):
    """score map shared by metrics.json and grade.json."""

    max_score: int = 100
    rules: list[ScoringRule] = Field(default_factory=list)


class RepPenalty(BaseModel):
    """one rule penalty applied to a rep."""

    rule_name: str
    points_lost: int
    measured: float | None = None
    target: float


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
    coaching: str = ""
    penalties: list[RepPenalty] = Field(default_factory=list)


class GradeResult(BaseModel):
    """full set grade parsed from grade.json."""

    score: int
    summary: str
    strengths: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    coaching: list[str] = Field(default_factory=list)
    scoring: ScoringInfo = Field(default_factory=ScoringInfo)
    reps: list[RepGrade] = Field(default_factory=list)


class JobResponse(BaseModel):
    """current state of one grading job."""

    job_id: str
    status: JobStatus
    progress: float
    stage: str
    error: str | None
    exercise: str | None
    detected_exercise: str | None
    detection_confidence: float | None
    result: GradeResult | None

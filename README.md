# AI Personal Trainer

Upload a workout video and get per-rep form grades, timestamped feedback, and a browser-playable skeleton overlay.

v1 exercises: squat, push-up, pull-up. Rule-based exercise modules split the video into reps and score depth, form, and tempo from pose metrics. An optional LLM call (`OPENCODE_API_KEY`) turns the metrics into a set grade, summary, strengths, issues, and per-rep cues. Without a key (or if the LLM call fails), grading falls back to a deterministic rule-based grade derived from rep scores.

See [STYLE.md](STYLE.md) for conventions and [PLAN.md](PLAN.md) for the roadmap.

## Requirements

- Python 3.12 (pinned in `.python-version`)
- [`uv`](https://docs.astral.sh/uv/)
- FFmpeg (used for probing, frame decode, and overlay encoding)

## Setup

```bash
uv sync
cp .env.example .env
# edit .env: set OPENCODE_API_KEY (leave empty to use rule-based grading)

# the pose model is expected at models/pose_landmarker_heavy.task (not committed)
mkdir -p models
curl -fL -o models/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
```

Optional overrides in `.env`: `OPENCODE_BASE_URL` (default `https://opencode.ai/inference/go/openai/v1`; pay-as-you-go console keys use `https://opencode.ai/inference/openai/v1`), `OPENCODE_MODEL` (default `deepseek-v4.1-flash`), and path settings such as `JOBS_DIR`, `VIDEOS_DIR`, `WEB_DIR`, `POSE_MODEL_PATH` as defined in `app/core/config.py`. Settings are read from `.env` and the process environment.

## Run

### Web app

```bash
uv run uvicorn app.main:app
```

Open http://127.0.0.1:8000. Upload a video, pick the exercise, and the page polls the job until the overlay and rep report are ready. FastAPI docs at `/docs`.

API routes:

- `GET /api/health`
- `POST /api/jobs` (multipart `file` + form `exercise`: `squat`, `pushup`, or `pullup`) -> returns `job_id`
- `GET /api/jobs/{job_id}` -> status, progress, stage, error, and grade result when done
- `GET /api/jobs/{job_id}/overlay` -> overlay mp4

Per-job artifacts live in `jobs/<job_id>/`: `landmarks.json`, `metrics.json`, `grade.json`, `overlay.mp4`, plus job metadata.

### CLI

```bash
uv run python -m trainer videos/squat.mp4
uv run python -m trainer videos/clip.mp4 --exercise pushup --out jobs/my-run
```

The exercise is guessed from the filename when `--exercise` is omitted. Output defaults to `jobs/cli-<video-stem>`, including `landmarks.json`, `metrics.json`, `grade.json`, and `overlay.mp4`.

## Camera assumptions

- Squat: side view (side-view joint angles and depth).
- Push-up: side view (elbow depth, body line, lockout).
- Pull-up: front or side view; the bar height is inferred from wrist position since the bar is not a landmark.

One person per clip, full body visible, good lighting. Landmarks that are low-visibility or occluded are dropped/smoothed.

## Project layout

```
app/                  FastAPI app: main.py, api/routes, schemas, services, core/config.py
pipeline/             processing library (no app imports, no env reads)
  ingest.py           ffprobe + ffmpeg decode
  pose.py             MediaPipe Pose Landmarker per frame (PoseTrack + landmarks.json)
  smooth.py           landmark smoothing, visibility filtering, joint angles
  calibrate.py        pixel-to-cm estimation and speed
  reps.py             shared rep splitter on joint-angle peaks/valleys
  exercises/          per-exercise rep scoring (squat, pushup, pullup)
  grading.py          OpenAI-compatible LLM grading + deterministic fallback
  overlay.py          skeleton overlay, rep stamp, chart strip (H.264 mp4)
  analysis.py         end-to-end video -> artifacts orchestration
trainer.py            CLI entry point (python -m trainer)
web/                  static HTML/CSS/JS served at / (no build step)
models/               downloaded pose_landmarker_heavy.task (gitignored)
videos/               sample input clips (gitignored)
jobs/                 per-job runtime outputs (gitignored)
tests/                pytest suite
```

## Quality gates

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

## Known limitations

- Metrics assume the camera views noted above; other angles can make angles/distances invalid.
- Single person only; occlusion, loose clothing, or bad lighting degrade landmarks.
- Frames are sampled at up to 15 fps for analysis, so very fast reps can be missed; no reps detected fails the job.
- The pull-up bar is not detected directly, only inferred from wrists.
- LLM grading needs network access and a valid key; errors fall back to the rule-based grade. The fallback is deterministic and does not produce coaching-quality prose.
- Pixel-to-cm calibration assumes an adult body (~170 cm) and standing proportions, so absolute speeds are approximate.
- Overlay rendering re-encodes with FFmpeg `libx264`, so FFmpeg must be installed with that encoder; long clips can take a while to process.

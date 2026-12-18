# AI Personal Trainer

Upload a workout video, get a per-rep form grade, timestamped feedback, and a playable skeleton overlay.
Exercises for v1: squat, pull-up, push-up. See [PLAN.md](PLAN.md) for the roadmap and [STYLE.md](STYLE.md) for conventions.

## Requirements

- Python 3.12 (pinned in `.python-version`)
- [uv](https://docs.astral.sh/uv/)
- FFmpeg

## Setup

```bash
uv sync
cp .env.example .env   # optional; fill in values as needed

# pose landmarker heavy model (not committed, ~30 MB)
mkdir -p models
curl -fL -o models/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
```

LLM defaults: OpenAI-compatible base URL `https://opencode.ai/inference/go/openai/v1`, model `deepseek-v4.1-flash` (DeepSeek V4.1 Flash 1214), key in `OPENCODE_API_KEY`. Override with `OPENCODE_BASE_URL` / `OPENCODE_MODEL`; pay-as-you-go console keys use `https://opencode.ai/inference/openai/v1`.

## Run

```bash
# api + static web page on http://127.0.0.1:8000
uv run uvicorn app.main:app --reload

# process a video from the cli (scaffold stub for now)
uv run python -m trainer videos/squat.mp4
```

- API routes live under `/api` (health check: `GET /api/health`).
- Interactive docs: `http://127.0.0.1:8000/docs`.
- Put sample clips in `videos/`. Per-job outputs are written to `jobs/<job_id>/`.

## Checks

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

## Layout

```
app/            fastapi application (routes, schemas, services, config)
pipeline/       video processing library (ingest, pose, metrics, grading, overlay)
trainer.py      cli entry point
web/            static html/js/css served by fastapi
models/         downloaded pose model weights (gitignored)
videos/         sample input clips (gitignored)
jobs/           per-job runtime output (gitignored)
tests/          pytest suite
```

# AI Personal Trainer

Upload a workout video and get per-rep form grades, timestamped feedback, and a browser-playable skeleton overlay.

v1 exercises: squat, push-up, pull-up. The pipeline auto-detects which exercise a clip shows, splits the video into reps, and scores depth, form, and tempo from pose metrics. An optional LLM call (`OPENCODE_API_KEY`) turns the metrics into a set grade, summary, strengths, issues, and per-rep cues. Without a key (or if the LLM call fails), grading falls back to a deterministic rule-based grade derived from rep scores.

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

Open http://127.0.0.1:8000. Upload a video and the pipeline auto-detects the exercise, processes the job in the background, and the page polls until the overlay and rep report are ready. FastAPI docs at `/docs`.

Exercise detection sends raw pose landmarks over time to the configured LLM: image size, fps, duration, a landmark-name legend, and all 33 landmarks sampled to about 3 frames per second (capped at 40 frames, with missing values as null). The model reasons from the motion and returns the exercise name, confidence and a short reason using the same client and session header as grading. Detection requires `OPENCODE_API_KEY`; without a key, pass `--exercise` (or the `exercise` form field) to skip detection. If the model returns `none`, invalid output after one retry, or the request fails, the job fails instead of guessing.

API routes:

- `GET /api/health`
- `POST /api/jobs` (multipart `file`, optional form `exercise`: `squat`, `pushup`, or `pullup` as an override) -> returns `job_id`
- `GET /api/jobs/{job_id}` -> `status`, `progress`, `stage`, `error`, `exercise` (the override or `null`), `detected_exercise`, `detection_confidence`, and the grade `result` when done
- `GET /api/jobs/{job_id}/overlay` -> overlay mp4

Per-job artifacts live in `jobs/<job_id>/`: `landmarks.json`, `metrics.json`, `grade.json`, `overlay.mp4`, plus job metadata. `metrics.json` and `grade.json` include `exercise`, `detected_exercise`, `detection_confidence`, and `detection_reason` (1.0 confidence and null reason when an override was supplied).

### CLI

```bash
uv run python -m trainer videos/squat.mp4
uv run python -m trainer videos/clip.mp4 --exercise pushup --out jobs/my-run
```

The exercise is auto-detected from the video with the LLM when `--exercise` is omitted; pass `--exercise` to override detection and skip the detection call (required when `OPENCODE_API_KEY` is not set). The detected exercise and confidence are printed with the report. Output defaults to `jobs/cli-<video-stem>`, including `landmarks.json`, `metrics.json`, `grade.json`, and `overlay.mp4`.

## How scores are assigned

Each rep starts at 100 and loses the penalty points of every failed rule; the final rep score is clamped to 0-100. The same rules are written to `metrics.json` and `grade.json` under `scoring` (`max_score` 100 plus the rule list), each failed rule is recorded as a `penalties` entry with its measured value, target and points lost, and the CLI prints the score map before the rep list.

### Squat (`pipeline/exercises/squat.py`)

| Rule | Target | Penalty | Cue |
| --- | --- | --- | --- |
| `squat_depth` | `min_knee_angle_deg` <= 100 deg | 20 | squat deeper for full depth |
| `hip_below_knee` | `hip_below_knee_cm` >= 0 cm | 15 | lower hips below knees |
| `back_angle` | `back_angle_deg` <= 35 deg | 20 | keep torso more upright |
| `knee_forward` | `knee_forward_cm` <= 5 cm | 10 | keep knees behind toes |
| `tempo` | `tempo_phase_s` (shorter of descent and ascent) >= 0.3 s | 5 | control tempo through the rep |

### Push-up (`pipeline/exercises/pushup.py`)

| Rule | Target | Penalty | Cue |
| --- | --- | --- | --- |
| `elbow_depth` | `elbow_depth_deg` <= 100 deg | 25 | lower your chest until your elbows close further |
| `body_line` | abs(`body_line_deg`) <= 10 deg | 20 | brace your core so hips stay in line with shoulders and ankles |
| `lockout` | `lockout_deg` >= 155 deg | 20 | press all the way up until your elbows are straight |
| `tempo` | `tempo_s` >= 1.0 s | 10 | slow the rep down and control both phases |

### Pull-up (`pipeline/exercises/pullup.py`)

| Rule | Target | Penalty | Cue |
| --- | --- | --- | --- |
| `chin_over_bar` | `chin_clearance_cm` >= 0 cm | 30 | pull higher until your chin clears the bar |
| `full_hang` | `full_hang_elbow_deg` >= 155 deg | 25 | lower all the way down to straight arms between reps |
| `body_swing` | `hip_swing_cm` <= 12 cm | 20 | brace your core and keep your hips still |

`chin_clearance_cm` uses the inferred bar height and assumes the chin is 5 cm below the nose. When a rule's measurement is missing, the push-up depth and lockout rules and all pull-up rules count as failed, while missing squat measurements, the push-up body-line rule and the push-up tempo rule are skipped.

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
  detect.py           auto-detect exercise from raw landmarks via the LLM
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
- LLM exercise detection needs network access and a valid key; without a key the user must pass `--exercise` to skip detection. Invalid answers are retried once, then the job fails.
- LLM grading needs network access and a valid key; errors fall back to the rule-based grade. The fallback is deterministic and builds coaching text from the rule issues, measured values and targets, but it is terser than the LLM coach.
- Pixel-to-cm calibration assumes an adult body (~170 cm) and standing proportions, so absolute speeds are approximate.
- Overlay rendering re-encodes with FFmpeg `libx264`, so FFmpeg must be installed with that encoder; long clips can take a while to process.

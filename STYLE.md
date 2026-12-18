# code style

this repo grades workout videos. it has three parts that must stay separable: a fastapi web app, a video processing pipeline, and a static web page. keep code boring, typed, and easy to test. prefer the simplest thing that works; do not add abstractions before a second caller needs them.

## tooling

use `uv` for everything. never call `pip` directly.

- `uv sync` installs the locked environment
- `uv add <package>` / `uv add --dev <package>` changes dependencies and updates `pyproject.toml` + `uv.lock`
- prefix commands with `uv run` (e.g. `uv run pytest`)
- commit `uv.lock`; never edit it by hand
- `.python-version` pins Python 3.12

tools and their config live in `pyproject.toml`:

- `ruff` formats and lints (line length 100, double quotes, sorted imports)
- `mypy` runs in strict mode
- `pytest` runs the test suite

dependency notes: mediapipe pulls in `opencv-contrib-python`, which provides `cv2`. do not add another opencv distribution (`opencv-python`, `opencv-python-headless`) alongside it; multiple opencv wheels share the `cv2/` directory and overwrite each other's files. `httpx2` is the http client used by fastapi's test client and the grading client.

a change is done when all of these pass:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

## repository layout

```
app/                  fastapi app only; no video or ml logic
  main.py             create_app(), lifespan, router and static mounts; stays thin
  api/
    router.py         aggregates all route modules onto api_router
    routes/<domain>.py  http endpoint handlers, one APIRouter per domain
  core/
    config.py         Settings (pydantic-settings) and get_settings()
  schemas/<domain>.py request and response models
  services/<domain>.py  orchestration: jobs, files, threads/processes, llm calls
pipeline/             processing library; no fastapi, no env reads
  ingest.py           probe video, save upload, decode frames
  pose.py             mediapipe landmarks per frame
  smooth.py           landmark smoothing and visibility filtering
  calibrate.py        pixel-to-cm and speed estimation
  reps.py             shared rep splitter on joint-angle peaks and valleys
  exercises/<name>.py one module per exercise (squat, pushup, pullup)
  grading.py          llm grading client (metrics in, json out)
  overlay.py          skeleton overlay + chart rendering
trainer.py            cli entry point: python -m trainer <video>
web/                  static frontend served at /; no build step
models/               downloaded pose landmarker weights (contents gitignored)
videos/               sample input clips (contents gitignored)
jobs/                 runtime job outputs (contents gitignored)
tests/                pytest suite mirroring the packages above
```

create files only when a real domain needs them. do not add generic `utils.py`, `models.py`, or `helpers.py` dumping grounds; name modules after what they do.

## dependency direction

```
app.api.routes  ->  app.schemas, app.services, app.core
app.services    ->  pipeline, app.core
pipeline        ->  python stdlib + numpy / cv2 / mediapipe / httpx2
```

- `pipeline/` imports nothing from `app/` or `web/`. it never reads environment variables or opens a settings object. every input (paths, arrays, api key, output dir) is an explicit argument, so the same code runs from the api and the cli.
- `app/services/` is the only place that connects http-triggered work to `pipeline/`. it may touch the filesystem and jobs directory. it does not import `Request`, `HTTPException`, or other fastapi http types; raise your own exceptions instead and let routes translate them.
- `app/api/routes/` only handles http: parse and validate input, call a service, return a schema, pick a status code. no ffmpeg, numpy, file processing, or subprocess calls here.
- `app/core/` holds cross-cutting infrastructure (config, logging setup, shared exceptions). not business logic.
- `web/` talks to the backend only through `/api` http calls.

## where new code goes

- **new endpoint:** request/response models in `app/schemas/<domain>.py`, logic in `app/services/<domain>.py`, route in `app/api/routes/<domain>.py`, then register the router in `app/api/router.py`. add a test in `tests/test_api/test_<domain>.py`.
- **new exercise:** `pipeline/exercises/<name>.py` implementing the shared exercise interface, reusing the rep splitter in `pipeline/reps.py`; register it in the exercise lookup. no per-exercise copy of rep splitting or smoothing.
- **new processing stage:** one module in `pipeline/` with pure, typed functions. numpy arrays stay inside; convert to lists/dicts before writing json.
- **new setting or secret:** add a field to `Settings` in `app/core/config.py` and document it in `.env.example`. never call `os.environ` anywhere else. secrets use `SecretStr`.
- **new static asset:** put it in `web/`. no cdn scripts, no build step, no framework.
- **new job artifact:** lives inside `jobs/<job_id>/`. the directory layout is owned by the services layer; pass the job directory into pipeline functions as an argument.

## job storage convention

- one directory per job: `jobs/<job_id>/`, with `job_id` generated server-side (e.g. `uuid4().hex`). never build paths from a user-supplied filename.
- standard artifacts: `landmarks.json`, `metrics.json`, `grade.json`, `overlay.mp4` (plus a small job metadata file managed by services).
- `jobs/` and `videos/` contents are gitignored; only `.gitkeep` is tracked. never import code from either.
- use `pathlib.Path` everywhere, never string concatenation for paths.

## api conventions

- all json endpoints live under `/api`; the static page and its assets are mounted at `/`. api routes are registered before the `/` static mount.
- resource paths are plural nouns: `/api/jobs`, `/api/jobs/{job_id}`. avoid verbs in paths unless it is a real action.
- one `APIRouter` per domain module with `tags=["<domain>"]`, aggregated in `app/api/router.py`. no route prefixes hardcoded across files; use the router prefix.
- handler signature is fully typed; the return annotation is the response schema. use `response_model=` only when you need to hide internal fields. set `status_code=` explicitly for non-200 responses (e.g. 202 for an accepted background job, 201 for created).
- pydantic models use snake_case fields and validate at the boundary. don't reuse an internal pipeline structure as a request model.
- errors: raise `HTTPException` in routes with a short `detail` message. 400 invalid input, 404 unknown job or artifact, 422 is automatic validation, 409 conflicting state. never leak tracebacks, filesystem paths, or secrets.
- uploads: never trust filenames or content-type. write to the job directory under a generated name, then validate by probing the file with ffmpeg/ffprobe.

## async and blocking work

- the event loop must never do cpu work or blocking io. video decode, mediapipe, opencv, numpy loops, and heavy file conversion are slow: they run in a worker thread/process or background job, never inline in an `async def`.
- `async def` is for code that awaits async io. blocking functions belong in `pipeline/` as plain `def` and are offloaded by `app/services/` (e.g. `asyncio.to_thread`, a thread/process pool, or fastapi background tasks calling a sync function). never call `time.sleep` in async code.
- job execution and progress/status updates are managed in `app/services/`. routes only enqueue the job and return its id.
- background jobs must record failures on the job (status + error message) instead of dying silently, and log with the `job_id`.

## python style

- python 3.12 syntax: `list[str]`, `dict[str, float]`, `str | None`, `match` where clearer than if-chains. no `typing.List`/`Optional`.
- four-space indent, double quotes, max line length 100, trailing commas on multiline calls. let `ruff format` decide layout.
- imports grouped stdlib / third-party / first-party, absolute only (`from app.schemas.jobs import JobResponse`, `from pipeline import reps`). never wildcard imports.
- naming: `snake_case` for modules, functions, variables; `PascalCase` for classes and pydantic models; `UPPER_SNAKE_CASE` for constants. booleans read as `is_...` / `has_...`. private helpers get a leading underscore. prefer clear names over short ones (`video_path`, not `vp`).
- every function and method has typed parameters and a return type, including tests. mypy strict must pass. avoid `Any`; if a `# type: ignore[code]` is unavoidable, include the specific code and a short reason. don't use untyped decorators.
- use dataclasses for internal structured data (landmarks, rep, metric results) and pydantic only at boundaries (api schemas, settings, llm json contracts).
- functions do one thing and are pure in `pipeline/` unless they write an output file passed in as a path. avoid boolean parameters that switch a function between two behaviors; write two named functions.
- units are explicit in names and docstrings: `_s` seconds, `_ms`, `_deg` degrees, `_cm`, `_px`, `_mps` meters per second. timestamps are seconds (float) unless suffixed otherwise.
- comments are lowercase, explain why (not what), and never restate the code. docstrings are lowercase too. no commented-out code, no dead code, no stale todos.
- raise specific exceptions with actionable messages; don't catch `Exception` unless you are at a job boundary and re-raise or record the failure. never use assertions for runtime validation of external input.
- logging uses `logging.getLogger(__name__)`, never `print`, except user-facing output in `trainer.py`. never log api keys or full request bodies.
- no secrets or machine-specific paths in code. defaults come from `Settings`; tests pass explicit values or monkeypatch `get_settings` (clearing its cache with `get_settings.cache_clear()`).

## frontend style

- vanilla html, css, and es modules in `web/`. no npm, no bundler, no frameworks.
- keep markup in `index.html`, styles in `styles.css`, behavior in `app.js` (split into more modules only when it grows). use relative `/api/...` urls and let fastapi serve everything from the same origin.
- talk to the api through small named functions (`uploadVideo`, `getJob`) that return parsed json and handle non-2xx responses with a readable message.
- render server data with `textContent` or safe dom builders, never `innerHTML` with api/model strings.
- show clear states: idle, uploading, processing (poll status), done, failed.

## tests

- tests live in `tests/` mirroring source packages: `tests/test_api/test_<domain>.py`, `tests/test_pipeline/test_<stage>.py`, `tests/test_services/...`, `tests/test_cli.py`. shared fixtures go in `tests/conftest.py`.
- name tests for behavior: `test_health_returns_ok`, `test_rejects_missing_file`. one behavior per test, arrange-act-assert, no logic in asserts beyond simple comparisons.
- api tests use fastapi's `TestClient` through the `client` fixture. override settings/dependencies instead of touching real `jobs/` or `videos/`; use pytest's `tmp_path` for any files.
- pipeline tests use small synthetic landmark arrays/dicts, not real videos or model downloads. no network calls in unit tests; stub http clients or inject fakes.
- cli tests call `trainer.main([...])` with `tmp_path` and `capsys`; don't spawn subprocesses unless testing process behavior.
- keep tests fast (seconds, not minutes) and deterministic.

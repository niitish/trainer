# Plan: AI personal trainer (rep grading from video)

Goal: upload a workout video, get a per-rep form grade, feedback with timestamps, and a playable overlay.
Exercises for v1: squat, pull-up, push-up.
Starting point: empty repo, Python 3.12 and ffmpeg installed. Sample clips will be put in ./videos by you.

## How it runs
- One FastAPI process serves both the API and a plain static web page (no separate frontend build)
- Start with one command: uvicorn app.main:app
- Upload returns a job id, processing runs in a background task, the page polls for status
- Same pipeline is also callable as a CLI: python -m trainer videos/squat.mp4
- Results stored on disk per job: landmarks json, metrics json, grade json, overlay mp4

## Stack
- Python, FastAPI, FFmpeg, MediaPipe Pose Landmarker (Heavy), OpenCV, NumPy
- LLM through the opencode API, model deepseek v4.1 flash 1214 (exact model id and base url to verify against opencode docs, key in env var)
- Web page: vanilla HTML and JS, video player plus rep list

## Steps
1. Scaffold: venv, pyproject, folders (app, pipeline, web, videos, jobs)
2. Ingest: save upload, probe fps and duration, decode frames with ffmpeg
3. Pose: MediaPipe per frame, store 33 landmarks plus timestamps as json
4. Smooth landmarks, drop low-visibility frames
5. Calibrate pixels to cm from body proportions (bar and body speed in m/s)
6. Exercise rules, one module each, sharing a common rep splitter on joint-angle peaks and valleys
7. Squat: depth, back angle, knee tracking, tempo
8. Push-up: elbow depth, body line (hip sag), lockout, tempo
9. Pull-up: chin over bar, full hang, body swing, tempo
10. Per-rep metrics json, plus speed drop across the set
11. LLM grade: metrics in, json out (score, strengths, issues, timestamps)
12. Overlay: skeleton coloured by rep grade, per-rep stamp, chart strip, ghost reference if time allows
13. Web page: upload, progress, overlay player, rep list that seeks to timestamps
14. Easter eggs: rep counter sound, rank titles, confetti on a perfect rep
15. Tests on your clips, README with run steps

## Open questions
- Exercise detection: you pick the exercise in the UI, or auto-detect from the video?
- Camera angles in your clips: side view for all three?

## Risks
- Front or angled views make some metrics invalid
- Pull-up bar is not a landmark, so bar height must be inferred from wrists
- Occlusion causes noisy landmarks, smoothing matters
- Long videos are slow, process at reduced frame rate
- Instagram reference still unread

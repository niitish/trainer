"""render a skeleton, rep stamp and score chart onto a workout video."""

import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from pipeline.pose import PoseTrack

Color = tuple[int, int, int]

# mediapipe pose landmark connection pairs (odd indices are the person's left side)
LANDMARK_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),
    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (9, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
    (27, 29),
    (29, 31),
    (27, 31),
    (28, 30),
    (30, 32),
    (28, 32),
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),
    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),
]

COLOR_GREEN_BGR: Color = (80, 210, 80)
COLOR_AMBER_BGR: Color = (0, 170, 255)
COLOR_RED_BGR: Color = (60, 60, 230)
COLOR_GREY_BGR: Color = (160, 160, 160)
COLOR_CHART_BACKGROUND_BGR: Color = (28, 28, 28)
COLOR_CHART_BOUNDARY_BGR: Color = (95, 95, 95)
COLOR_CHART_SIGNAL_BGR: Color = (220, 200, 110)


@dataclass(frozen=True)
class RepSpan:
    """one rep's time window and its grade score (0-100)."""

    index: int
    start_s: float
    end_s: float
    score: int


def _score_color(score: int) -> Color:
    """pick the skeleton colour for a rep score."""
    if score >= 85:
        return COLOR_GREEN_BGR
    if score >= 60:
        return COLOR_AMBER_BGR
    return COLOR_RED_BGR


def _active_span(spans: list[RepSpan], timestamp_s: float) -> RepSpan | None:
    """return the rep covering the timestamp, if any."""
    for span in spans:
        if span.start_s <= timestamp_s <= span.end_s:
            return span
    return None


def _nearest_track_index(track: PoseTrack, timestamp_s: float) -> int:
    """return the sampled track frame nearest to the video timestamp."""
    timestamps = track.timestamps_s
    if timestamps.size == 0:
        raise ValueError("pose track has no timestamps")
    return int(np.argmin(np.abs(timestamps - timestamp_s)))


def _draw_skeleton(frame: NDArray[np.uint8], points: NDArray[np.float64], color: Color) -> None:
    """draw one normalized 33-landmark pose onto a bgr frame."""
    height_px, width_px = frame.shape[:2]
    pixel_points: list[tuple[int, int] | None] = []
    for index in range(points.shape[0]):
        x = float(points[index, 0])
        y = float(points[index, 1])
        if math.isfinite(x) and math.isfinite(y):
            pixel_points.append((round(x * width_px), round(y * height_px)))
        else:
            pixel_points.append(None)

    thickness = max(1, min(width_px, height_px) // 200)
    radius = max(2, thickness + 1)
    for start_index, end_index in LANDMARK_CONNECTIONS:
        if start_index >= len(pixel_points) or end_index >= len(pixel_points):
            continue
        start = pixel_points[start_index]
        end = pixel_points[end_index]
        if start is None or end is None:
            continue
        cv2.line(frame, start, end, color, thickness, cv2.LINE_AA)
    for point in pixel_points:
        if point is None:
            continue
        cv2.circle(frame, point, radius, color, -1, cv2.LINE_AA)


def _draw_stamp(frame: NDArray[np.uint8], span: RepSpan, color: Color) -> None:
    """draw the active rep stamp such as 'REP 3  92' in the top-left corner."""
    height_px, width_px = frame.shape[:2]
    font_scale = max(0.35, min(1.2, height_px / 480.0, width_px / 640.0))
    thickness = max(1, round(font_scale * 2))
    origin = (8, 8 + round(22 * font_scale) + thickness)
    label = f"REP {span.index + 1}  {span.score}"
    cv2.putText(
        frame,
        label,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        label,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _time_to_chart_x(time_s: float, duration_s: float, left_px: int, right_px: int) -> int:
    """map a time in seconds to a clamped chart x coordinate."""
    ratio = min(1.0, max(0.0, time_s / duration_s))
    return left_px + round(ratio * (right_px - left_px))


def _draw_chart_signal(
    frame: NDArray[np.uint8],
    chart_signal: NDArray[np.float64],
    duration_s: float,
    left_px: int,
    right_px: int,
    top_px: int,
    bottom_px: int,
) -> None:
    """draw the normalized signal polyline inside the chart area."""
    sample_count = int(chart_signal.shape[0])
    if sample_count < 2:
        return
    finite = np.isfinite(chart_signal)
    if not np.any(finite):
        return
    finite_values = chart_signal[finite]
    minimum = float(np.min(finite_values))
    maximum = float(np.max(finite_values))
    value_span = maximum - minimum

    previous: tuple[int, int] | None = None
    for index in range(sample_count):
        value = float(chart_signal[index])
        if not math.isfinite(value):
            previous = None
            continue
        time_s = index * duration_s / (sample_count - 1)
        x_px = _time_to_chart_x(time_s, duration_s, left_px, right_px)
        normalized = (value - minimum) / value_span if value_span > 0 else 0.5
        y_px = bottom_px - round(normalized * (bottom_px - top_px))
        point = (x_px, y_px)
        if previous is not None:
            cv2.line(frame, previous, point, COLOR_CHART_SIGNAL_BGR, 1, cv2.LINE_AA)
        previous = point


def _draw_chart(
    frame: NDArray[np.uint8],
    chart_signal: NDArray[np.float64] | None,
    duration_s: float,
    spans: list[RepSpan],
    timestamp_s: float,
    active_color: Color,
) -> None:
    """draw the bottom chart strip with signal, rep boundaries and playhead."""
    height_px, width_px = frame.shape[:2]
    strip_height_px = min(height_px, max(16, min(height_px // 3, 160)))
    strip_top_px = height_px - strip_height_px
    cv2.rectangle(
        frame,
        (0, strip_top_px),
        (width_px - 1, height_px - 1),
        COLOR_CHART_BACKGROUND_BGR,
        -1,
    )
    left_px = 8
    right_px = max(left_px + 1, width_px - 8)
    top_px = strip_top_px + 6
    bottom_px = max(top_px + 1, height_px - 6)
    if duration_s <= 0:
        return

    for span in spans:
        for boundary_s in (span.start_s, span.end_s):
            x_px = _time_to_chart_x(boundary_s, duration_s, left_px, right_px)
            cv2.line(
                frame,
                (x_px, strip_top_px + 2),
                (x_px, bottom_px),
                COLOR_CHART_BOUNDARY_BGR,
                1,
            )
    if chart_signal is not None:
        signal = np.asarray(chart_signal, dtype=np.float64)
        _draw_chart_signal(frame, signal, duration_s, left_px, right_px, top_px, bottom_px)
    playhead_x_px = _time_to_chart_x(timestamp_s, duration_s, left_px, right_px)
    cv2.line(
        frame,
        (playhead_x_px, strip_top_px + 2),
        (playhead_x_px, height_px - 2),
        active_color,
        2,
    )


def _make_temp_path(output_path: Path, tag: str) -> Path:
    """create an empty unique temp mp4 path next to the output."""
    handle, name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.stem}.{tag}.",
        suffix=".mp4",
    )
    os.close(handle)
    return Path(name)


def _reencode_h264(raw_path: Path, output_path: Path) -> None:
    """re-encode the cv2 output to browser-playable h264 yuv420p and replace output."""
    temp_output_path = _make_temp_path(output_path, "h264")
    command = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(raw_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(temp_output_path),
    ]
    try:
        try:
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
        except FileNotFoundError as error:
            raise RuntimeError("ffmpeg is not installed") from error
        if completed.returncode != 0:
            detail = completed.stderr.strip() or "ffmpeg failed"
            raise RuntimeError(f"ffmpeg overlay encode failed: {detail}")
        temp_output_path.replace(output_path)
    finally:
        temp_output_path.unlink(missing_ok=True)


def _fallback_duration_s(track: PoseTrack, spans: list[RepSpan], fps: float) -> float:
    """estimate video duration when the container reports no frame count."""
    candidate_s = 1.0 / fps
    if track.timestamps_s.size > 0:
        candidate_s = max(candidate_s, float(np.max(track.timestamps_s)) + 1.0 / fps)
    for span in spans:
        candidate_s = max(candidate_s, span.end_s)
    return candidate_s


def _render_raw_video(
    video_path: Path,
    track: PoseTrack,
    spans: list[RepSpan],
    raw_path: Path,
    chart_signal: NDArray[np.float64] | None,
) -> None:
    """draw every source frame with cv2 and write the intermediate mp4."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"cannot open video: {video_path}")
    writer: cv2.VideoWriter | None = None
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"video has invalid frame rate: {video_path}")
        width_px = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height_px = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width_px <= 0 or height_px <= 0:
            raise ValueError(f"video has invalid dimensions: {video_path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count > 0:
            duration_s = frame_count / fps
        else:
            duration_s = _fallback_duration_s(track, spans, fps)

        fourcc = cv2.VideoWriter.fourcc("m", "p", "4", "v")
        writer = cv2.VideoWriter(str(raw_path), fourcc, fps, (width_px, height_px))
        if not writer.isOpened():
            raise RuntimeError(f"failed to open video writer: {raw_path}")

        frame_index = 0
        while True:
            read_ok, raw_frame = capture.read()
            if not read_ok:
                break
            frame = cast(NDArray[np.uint8], raw_frame)
            timestamp_s = frame_index / fps
            track_index = _nearest_track_index(track, timestamp_s)
            points = track.points[track_index]
            span = _active_span(spans, timestamp_s)
            color = _score_color(span.score) if span is not None else COLOR_GREY_BGR
            _draw_skeleton(frame, points, color)
            if span is not None:
                _draw_stamp(frame, span, color)
            _draw_chart(frame, chart_signal, duration_s, spans, timestamp_s, color)
            writer.write(frame)
            frame_index += 1
        if frame_index == 0:
            raise ValueError(f"video has no decodable frames: {video_path}")
    finally:
        if writer is not None:
            writer.release()
        capture.release()


def render_overlay(
    video_path: Path,
    track: PoseTrack,
    spans: list[RepSpan],
    output_path: Path,
    *,
    chart_signal: NDArray[np.float64] | None = None,
) -> None:
    """render skeleton, rep stamp and chart strip into a browser-playable mp4."""
    if not video_path.is_file():
        raise FileNotFoundError(f"video file not found: {video_path}")
    if track.timestamps_s.size == 0:
        raise ValueError("pose track has no timestamps")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = _make_temp_path(output_path, "raw")
    try:
        _render_raw_video(video_path, track, spans, raw_path, chart_signal)
        _reencode_h264(raw_path, output_path)
    finally:
        raw_path.unlink(missing_ok=True)

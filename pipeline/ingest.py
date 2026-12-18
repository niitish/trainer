"""probe video metadata and decode frames with ffmpeg."""

import json
import math
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, cast

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class VideoInfo:
    """metadata for one decodable video, with rotation already applied."""

    width_px: int
    height_px: int
    fps: float
    duration_s: float
    frame_count: int


def _as_dict(value: object, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a json object")
    return cast(dict[str, object], value)


def _as_list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a json list")
    return cast(list[object], value)


def _parse_fraction(value: object) -> float:
    if isinstance(value, str):
        parts = value.split("/")
        try:
            if len(parts) == 2:
                numerator = float(parts[0])
                denominator = float(parts[1])
                if denominator == 0:
                    return 0.0
                return numerator / denominator
            return float(value)
        except ValueError:
            return 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return 0.0


def _parse_positive_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        try:
            parsed = float(value)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(parsed) or parsed <= 0:
        return None
    return parsed


def _rotation_deg(stream: dict[str, object]) -> int:
    side_data = stream.get("side_data_list")
    if isinstance(side_data, list):
        for entry in cast(list[object], side_data):
            if isinstance(entry, dict):
                rotation = cast(dict[str, object], entry).get("rotation")
                parsed = _parse_fraction(rotation)
                if parsed != 0.0:
                    return round(parsed) % 360
    tags = stream.get("tags")
    if isinstance(tags, dict):
        rotate = cast(dict[str, object], tags).get("rotate")
        parsed = _parse_fraction(rotate)
        if parsed != 0.0:
            return round(parsed) % 360
    return 0


def _run_ffprobe(video_path: Path) -> dict[str, object]:
    if not video_path.is_file():
        raise ValueError(f"video file not found: {video_path}")
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as error:
        raise RuntimeError("ffprobe is not installed") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "ffprobe failed"
        raise ValueError(f"not a decodable video: {video_path} ({detail})")
    try:
        payload: object = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise ValueError(f"not a decodable video: {video_path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"not a decodable video: {video_path}")
    return cast(dict[str, object], payload)


def probe_video(video_path: Path) -> VideoInfo:
    """read video dimensions, frame rate, duration and frame count via ffprobe."""
    payload = _run_ffprobe(video_path)
    streams_value = payload.get("streams")
    if not isinstance(streams_value, list) or not streams_value:
        raise ValueError(f"not a decodable video: {video_path} (no video stream)")
    streams = cast(list[object], streams_value)
    stream = _as_dict(streams[0], "video stream")

    width = _required_int(stream.get("width"), "width")
    height = _required_int(stream.get("height"), "height")
    if width <= 0 or height <= 0:
        raise ValueError(f"not a decodable video: {video_path} (invalid dimensions)")

    rotation = _rotation_deg(stream)
    if rotation in (90, 270):
        width, height = height, width

    fps = _parse_fraction(stream.get("avg_frame_rate"))
    if fps <= 0:
        fps = _parse_fraction(stream.get("r_frame_rate"))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"not a decodable video: {video_path} (unknown frame rate)")

    format_value = payload.get("format")
    format_info: dict[str, object] = (
        _as_dict(format_value, "format") if isinstance(format_value, dict) else {}
    )
    duration_s = _parse_positive_float(stream.get("duration"))
    if duration_s is None:
        duration_s = _parse_positive_float(format_info.get("duration"))
    if duration_s is None:
        raise ValueError(f"not a decodable video: {video_path} (unknown duration)")

    raw_frames = stream.get("nb_frames")
    frame_count = _parse_int(raw_frames)
    if frame_count is None or frame_count <= 0:
        frame_count = round(fps * duration_s)

    return VideoInfo(
        width_px=width,
        height_px=height,
        fps=fps,
        duration_s=duration_s,
        frame_count=frame_count,
    )


def _required_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"video stream missing integer {name}")
    return value


def _parse_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _read_exact(stream: IO[bytes], size: int) -> bytes | None:
    buffer = bytearray()
    while len(buffer) < size:
        chunk = stream.read(size - len(buffer))
        if not chunk:
            if not buffer:
                return None
            raise ValueError("truncated video frame from ffmpeg")
        buffer.extend(chunk)
    return bytes(buffer)


def iter_frames(video_path: Path, target_fps: float) -> Iterator[tuple[float, NDArray[np.uint8]]]:
    """yield rgb frames at up to target_fps with timestamps in seconds."""
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError(f"target_fps must be positive, got {target_fps}")
    info = probe_video(video_path)
    output_fps = min(float(target_fps), info.fps)
    width_px = info.width_px
    height_px = info.height_px
    frame_bytes = width_px * height_px * 3

    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={output_fps:.6f}",
        "-an",
        "-sn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError as error:
        raise RuntimeError("ffmpeg is not installed") from error

    stdout = process.stdout
    if stdout is None:
        process.kill()
        process.wait()
        raise RuntimeError("failed to open ffmpeg stdout pipe")

    try:
        frame_index = 0
        while True:
            raw_frame = _read_exact(stdout, frame_bytes)
            if raw_frame is None:
                break
            frame = (
                np.frombuffer(raw_frame, dtype=np.uint8).reshape((height_px, width_px, 3)).copy()
            )
            yield frame_index / output_fps, frame
            frame_index += 1
        returncode = process.wait()
        if returncode != 0:
            raise ValueError(f"ffmpeg failed to decode {video_path} (exit code {returncode})")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        stdout.close()

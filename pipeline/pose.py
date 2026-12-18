"""mediapipe pose landmarks per frame."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import mediapipe as mp  # type: ignore[import-untyped]  # mediapipe ships no type stubs
import numpy as np
from mediapipe.tasks.python.core.base_options import (  # type: ignore[import-untyped]
    BaseOptions,
)
from mediapipe.tasks.python.vision import (  # type: ignore[import-untyped]
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
from numpy.typing import NDArray

LANDMARK_COUNT = 33


@dataclass(frozen=True)
class PoseTrack:
    """landmarks for every sampled frame of one video.

    points are normalized image coordinates (x right, y down, both 0..1).
    """

    fps: float
    width_px: int
    height_px: int
    timestamps_s: NDArray[np.float64]  # shape (n,)
    points: NDArray[np.float64]  # shape (n, 33, 2)
    visibility: NDArray[np.float64]  # shape (n, 33), 0..1


class _LandmarkLike(Protocol):
    x: float | None
    y: float | None
    visibility: float | None


class _PoseResultLike(Protocol):
    pose_landmarks: list[list[_LandmarkLike]]


class _Landmarker(Protocol):
    def detect_for_video(self, image: object, timestamp_ms: int) -> _PoseResultLike: ...

    def close(self) -> None: ...


def _create_landmarker(model_path: Path) -> _Landmarker:
    if not model_path.is_file():
        raise FileNotFoundError(f"pose model not found: {model_path}")
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
    )
    landmarker = PoseLandmarker.create_from_options(options)
    return cast(_Landmarker, landmarker)


def extract_pose(
    frames: Iterable[tuple[float, NDArray[np.uint8]]],
    model_path: Path,
    fps: float,
    width_px: int,
    height_px: int,
) -> PoseTrack:
    """run mediapipe pose landmarker over rgb frames at the given video fps."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    landmarker = _create_landmarker(model_path)
    timestamps_s: list[float] = []
    points_frames: list[NDArray[np.float64]] = []
    visibility_frames: list[NDArray[np.float64]] = []
    try:
        for timestamp_s, frame in frames:
            timestamps_s.append(float(timestamp_s))
            points = np.full((LANDMARK_COUNT, 2), np.nan, dtype=np.float64)
            visibility = np.zeros(LANDMARK_COUNT, dtype=np.float64)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(frame, dtype=np.uint8),
            )
            result = landmarker.detect_for_video(image, round(timestamp_s * 1000))
            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                for index, landmark in enumerate(landmarks[:LANDMARK_COUNT]):
                    if landmark.x is not None and landmark.y is not None:
                        points[index, 0] = float(landmark.x)
                        points[index, 1] = float(landmark.y)
                    if landmark.visibility is not None:
                        visibility[index] = float(landmark.visibility)
            points_frames.append(points)
            visibility_frames.append(visibility)
    finally:
        landmarker.close()

    if points_frames:
        points_array = np.stack(points_frames).astype(np.float64)
        visibility_array = np.stack(visibility_frames).astype(np.float64)
    else:
        points_array = np.empty((0, LANDMARK_COUNT, 2), dtype=np.float64)
        visibility_array = np.empty((0, LANDMARK_COUNT), dtype=np.float64)

    return PoseTrack(
        fps=float(fps),
        width_px=int(width_px),
        height_px=int(height_px),
        timestamps_s=np.asarray(timestamps_s, dtype=np.float64),
        points=points_array,
        visibility=visibility_array,
    )


def _json_number(value: float) -> float | None:
    if math.isnan(value):
        return None
    return float(value)


def track_to_dict(track: PoseTrack) -> dict[str, object]:
    """convert a pose track to json-friendly lists with nan as null."""
    points: list[list[list[float | None]]] = []
    for frame_index in range(track.points.shape[0]):
        frame_points: list[list[float | None]] = []
        for landmark_index in range(track.points.shape[1]):
            x = float(track.points[frame_index, landmark_index, 0])
            y = float(track.points[frame_index, landmark_index, 1])
            frame_points.append([_json_number(x), _json_number(y)])
        points.append(frame_points)

    visibility: list[list[float | None]] = []
    for frame_index in range(track.visibility.shape[0]):
        frame_visibility: list[float | None] = []
        for landmark_index in range(track.visibility.shape[1]):
            value = float(track.visibility[frame_index, landmark_index])
            frame_visibility.append(_json_number(value))
        visibility.append(frame_visibility)

    return {
        "fps": float(track.fps),
        "width_px": int(track.width_px),
        "height_px": int(track.height_px),
        "timestamps_s": [float(value) for value in track.timestamps_s],
        "points": points,
        "visibility": visibility,
    }


def _field(data: dict[str, object], key: str) -> object:
    if key not in data:
        raise ValueError(f"pose track missing field: {key}")
    return data[key]


def _as_list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return cast(list[object], value)


def _required_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    return float(value)


def _required_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _nullable_float(value: object, name: str) -> float:
    if value is None:
        return math.nan
    return _required_float(value, name)


def _parse_points(data: dict[str, object]) -> NDArray[np.float64]:
    raw_frames = _as_list(_field(data, "points"), "points")
    points = np.full((len(raw_frames), LANDMARK_COUNT, 2), np.nan, dtype=np.float64)
    for frame_index, raw_frame in enumerate(raw_frames):
        landmarks = _as_list(raw_frame, f"points[{frame_index}]")
        if len(landmarks) != LANDMARK_COUNT:
            raise ValueError(
                f"points[{frame_index}] must have {LANDMARK_COUNT} landmarks, got {len(landmarks)}"
            )
        for landmark_index, raw_landmark in enumerate(landmarks):
            coords = _as_list(raw_landmark, f"points[{frame_index}][{landmark_index}]")
            if len(coords) != 2:
                raise ValueError(f"points[{frame_index}][{landmark_index}] must have x and y")
            points[frame_index, landmark_index, 0] = _nullable_float(
                coords[0], f"points[{frame_index}][{landmark_index}][0]"
            )
            points[frame_index, landmark_index, 1] = _nullable_float(
                coords[1], f"points[{frame_index}][{landmark_index}][1]"
            )
    return points


def _parse_visibility(data: dict[str, object]) -> NDArray[np.float64]:
    raw_frames = _as_list(_field(data, "visibility"), "visibility")
    visibility = np.zeros((len(raw_frames), LANDMARK_COUNT), dtype=np.float64)
    for frame_index, raw_frame in enumerate(raw_frames):
        values = _as_list(raw_frame, f"visibility[{frame_index}]")
        if len(values) != LANDMARK_COUNT:
            raise ValueError(
                f"visibility[{frame_index}] must have {LANDMARK_COUNT} values, got {len(values)}"
            )
        for landmark_index, raw_value in enumerate(values):
            visibility[frame_index, landmark_index] = _nullable_float(
                raw_value, f"visibility[{frame_index}][{landmark_index}]"
            )
    return visibility


def track_from_dict(data: dict[str, object]) -> PoseTrack:
    """rebuild a pose track from the landmarks.json dict shape."""
    fps = _required_float(data.get("fps"), "fps")
    width_px = _required_int(data.get("width_px"), "width_px")
    height_px = _required_int(data.get("height_px"), "height_px")
    raw_timestamps = _as_list(_field(data, "timestamps_s"), "timestamps_s")
    timestamps_s = np.asarray(
        [_required_float(value, "timestamps_s entry") for value in raw_timestamps],
        dtype=np.float64,
    )
    points = _parse_points(data)
    visibility = _parse_visibility(data)
    frame_count = len(raw_timestamps)
    if points.shape[0] != frame_count:
        raise ValueError("points frame count must match timestamps_s")
    if visibility.shape[0] != frame_count:
        raise ValueError("visibility frame count must match timestamps_s")
    return PoseTrack(
        fps=fps,
        width_px=width_px,
        height_px=height_px,
        timestamps_s=timestamps_s,
        points=points,
        visibility=visibility,
    )

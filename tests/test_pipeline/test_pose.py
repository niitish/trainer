import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from pipeline import pose
from pipeline.pose import PoseTrack, extract_pose, track_from_dict, track_to_dict


class _FakeLandmark:
    def __init__(self, x: float | None, y: float | None, visibility: float | None) -> None:
        self.x = x
        self.y = y
        self.visibility = visibility


class _FakeResult:
    def __init__(self, pose_landmarks: list[list[_FakeLandmark]]) -> None:
        self.pose_landmarks = pose_landmarks


class _FakeLandmarker:
    def __init__(self, results: list[_FakeResult]) -> None:
        self._results = results
        self.timestamps_ms: list[int] = []
        self.is_closed = False

    def detect_for_video(self, image: object, timestamp_ms: int) -> _FakeResult:
        self.timestamps_ms.append(timestamp_ms)
        del image
        return self._results[len(self.timestamps_ms) - 1]

    def close(self) -> None:
        self.is_closed = True


def _sample_track() -> PoseTrack:
    timestamps_s = np.array([0.0, 0.1], dtype=np.float64)
    points = np.zeros((2, 33, 2), dtype=np.float64)
    points[0, 0] = [0.25, 0.5]
    points[0, 1] = [np.nan, np.nan]
    points[1] = np.nan
    visibility = np.zeros((2, 33), dtype=np.float64)
    visibility[0, 0] = 0.9
    visibility[1, 0] = 0.1
    return PoseTrack(
        fps=10.0,
        width_px=320,
        height_px=240,
        timestamps_s=timestamps_s,
        points=points,
        visibility=visibility,
    )


def test_extract_pose_uses_landmarker_and_keeps_missing_detection_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detected_landmarks = [_FakeLandmark(i / 100.0, i / 200.0, 0.5) for i in range(33)]
    fake_landmarker = _FakeLandmarker([_FakeResult([detected_landmarks]), _FakeResult([])])
    model_path = Path("fake_pose.task")

    def fake_create(requested_path: Path) -> _FakeLandmarker:
        assert requested_path == model_path
        return fake_landmarker

    monkeypatch.setattr(pose, "_create_landmarker", fake_create)
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    frames: list[tuple[float, NDArray[np.uint8]]] = [(0.0, frame), (0.5, frame)]

    track = extract_pose(frames, model_path, fps=2.0, width_px=6, height_px=4)

    assert track.fps == 2.0
    assert track.width_px == 6
    assert track.height_px == 4
    assert fake_landmarker.timestamps_ms == [0, 500]
    assert fake_landmarker.is_closed
    assert track.timestamps_s.tolist() == [0.0, 0.5]
    assert track.points.shape == (2, 33, 2)
    assert track.visibility.shape == (2, 33)
    assert track.points[0, 0, 0] == pytest.approx(0.0)
    assert track.points[0, 1, 0] == pytest.approx(0.01)
    assert track.points[0, 1, 1] == pytest.approx(0.005)
    assert track.visibility[0, 5] == pytest.approx(0.5)
    assert np.isnan(track.points[1]).all()
    assert (track.visibility[1] == 0.0).all()


def test_extract_pose_handles_no_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_landmarker = _FakeLandmarker([])

    def fake_create(model_path: Path) -> _FakeLandmarker:
        del model_path
        return fake_landmarker

    monkeypatch.setattr(pose, "_create_landmarker", fake_create)
    model_path = Path("fake_pose.task")

    track = extract_pose(iter(()), model_path, fps=10.0, width_px=16, height_px=8)

    assert track.timestamps_s.shape == (0,)
    assert track.points.shape == (0, 33, 2)
    assert track.visibility.shape == (0, 33)
    assert fake_landmarker.is_closed


def test_track_dict_round_trip_uses_null_for_nan() -> None:
    track = _sample_track()
    payload = track_to_dict(track)
    assert payload["width_px"] == 320
    assert payload["height_px"] == 240
    points_payload = cast(list[list[list[float | None]]], payload["points"])
    assert points_payload[0][1] == [None, None]
    assert points_payload[1][0] == [None, None]

    encoded = json.dumps(payload)
    assert "NaN" not in encoded
    decoded = cast(dict[str, object], json.loads(encoded))
    restored = track_from_dict(decoded)

    assert restored.fps == track.fps
    assert restored.width_px == track.width_px
    assert restored.height_px == track.height_px
    assert np.allclose(restored.timestamps_s, track.timestamps_s)
    assert np.allclose(restored.points, track.points, equal_nan=True)
    assert np.allclose(restored.visibility, track.visibility, equal_nan=True)


def test_track_from_dict_rejects_missing_field() -> None:
    with pytest.raises(ValueError, match="missing field"):
        track_from_dict({"fps": 10.0, "width_px": 10, "height_px": 10})

import json
import subprocess
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import pytest

from pipeline import overlay
from pipeline.overlay import (
    COLOR_AMBER_BGR,
    COLOR_GREEN_BGR,
    COLOR_RED_BGR,
    RepSpan,
    _active_span,
    _nearest_track_index,
    _score_color,
    render_overlay,
)
from pipeline.pose import LANDMARK_COUNT, PoseTrack


def _make_synthetic_video(path: Path, *, width_px: int = 64, height_px: int = 48) -> None:
    fps = 10.0
    frame_count = 12
    fourcc = cv2.VideoWriter.fourcc("m", "p", "4", "v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width_px, height_px))
    assert writer.isOpened()
    for frame_index in range(frame_count):
        frame = np.full((height_px, width_px, 3), 24, dtype=np.uint8)
        frame[:, frame_index * 4 : frame_index * 4 + 4] = 90
        writer.write(frame)
    writer.release()


def _fake_track(*, width_px: int = 64, height_px: int = 48) -> PoseTrack:
    timestamps_s = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)
    points = np.zeros((len(timestamps_s), LANDMARK_COUNT, 2), dtype=np.float64)
    for landmark_index in range(LANDMARK_COUNT):
        x = 0.2 + 0.6 * ((landmark_index % 3) / 2.0)
        y = 0.1 + 0.8 * (landmark_index / float(LANDMARK_COUNT - 1))
        points[:, landmark_index, 0] = x
        points[:, landmark_index, 1] = y
    points[:, 1, :] = np.nan
    visibility = np.ones((len(timestamps_s), LANDMARK_COUNT), dtype=np.float64)
    return PoseTrack(
        fps=5.0,
        width_px=width_px,
        height_px=height_px,
        timestamps_s=timestamps_s,
        points=points,
        visibility=visibility,
    )


def _probe_stream(path: Path) -> dict[str, object]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = cast(dict[str, object], json.loads(completed.stdout))
    streams = cast(list[object], payload["streams"])
    return cast(dict[str, object], streams[0])


def test_render_overlay_writes_browser_playable_mp4(tmp_path: Path) -> None:
    video_path = tmp_path / "input.mp4"
    _make_synthetic_video(video_path)
    track = _fake_track()
    spans = [
        RepSpan(index=1, start_s=0.0, end_s=0.3, score=92),
        RepSpan(index=2, start_s=0.4, end_s=0.7, score=68),
        RepSpan(index=3, start_s=0.8, end_s=1.0, score=40),
    ]
    chart_signal = np.linspace(0.0, 1.0, 24, dtype=np.float64)
    output_path = tmp_path / "out" / "overlay.mp4"

    render_overlay(video_path, track, spans, output_path, chart_signal=chart_signal)

    assert output_path.is_file()
    stream = _probe_stream(output_path)
    assert stream["codec_name"] == "h264"
    assert stream["pix_fmt"] == "yuv420p"
    assert stream["width"] == 64
    assert stream["height"] == 48
    assert int(str(stream["nb_read_frames"])) == 12
    data = output_path.read_bytes()
    assert 0 <= data.find(b"moov") < data.find(b"mdat")


def test_render_overlay_without_chart_signal_keeps_frame_count(tmp_path: Path) -> None:
    video_path = tmp_path / "input.mp4"
    _make_synthetic_video(video_path)
    track = _fake_track()
    spans = [RepSpan(index=1, start_s=0.0, end_s=1.0, score=90)]
    output_path = tmp_path / "overlay.mp4"

    render_overlay(video_path, track, spans, output_path)

    assert output_path.is_file()
    stream = _probe_stream(output_path)
    assert stream["width"] == 64
    assert stream["height"] == 48
    assert int(str(stream["nb_read_frames"])) == 12


def test_render_overlay_rejects_missing_video(tmp_path: Path) -> None:
    track = _fake_track()
    with pytest.raises(FileNotFoundError, match="video file not found"):
        render_overlay(tmp_path / "missing.mp4", track, [], tmp_path / "out.mp4")


def test_draw_stamp_uses_one_based_rep_number(monkeypatch: pytest.MonkeyPatch) -> None:
    labels: list[str] = []

    def fake_put_text(*args: object) -> None:
        labels.append(str(args[1]))

    monkeypatch.setattr("pipeline.overlay.cv2.putText", fake_put_text)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)

    overlay._draw_stamp(frame, RepSpan(index=0, start_s=0.0, end_s=1.0, score=100), (0, 255, 0))

    assert labels
    assert labels[0] == "REP 1  100"


def test_score_color_thresholds() -> None:
    assert _score_color(100) == COLOR_GREEN_BGR
    assert _score_color(85) == COLOR_GREEN_BGR
    assert _score_color(84) == COLOR_AMBER_BGR
    assert _score_color(60) == COLOR_AMBER_BGR
    assert _score_color(59) == COLOR_RED_BGR
    assert _score_color(0) == COLOR_RED_BGR


def test_active_span_includes_boundaries_and_gaps() -> None:
    spans = [
        RepSpan(index=1, start_s=0.5, end_s=1.0, score=90),
        RepSpan(index=2, start_s=2.0, end_s=3.0, score=70),
    ]
    assert _active_span(spans, 0.4) is None
    assert _active_span(spans, 0.5) == spans[0]
    assert _active_span(spans, 1.5) is None
    assert _active_span(spans, 3.0) == spans[1]


def test_nearest_track_index_picks_closest_timestamp() -> None:
    track = _fake_track()
    assert _nearest_track_index(track, 0.31) == 2
    assert _nearest_track_index(track, 0.09) == 0
    assert _nearest_track_index(track, 5.0) == 5


def test_nearest_track_index_rejects_empty_track(tmp_path: Path) -> None:
    track = PoseTrack(
        fps=5.0,
        width_px=64,
        height_px=48,
        timestamps_s=np.empty(0, dtype=np.float64),
        points=np.empty((0, LANDMARK_COUNT, 2), dtype=np.float64),
        visibility=np.empty((0, LANDMARK_COUNT), dtype=np.float64),
    )
    video_path = tmp_path / "dummy.mp4"
    video_path.write_bytes(b"")
    with pytest.raises(ValueError, match="no timestamps"):
        _nearest_track_index(track, 0.0)
    with pytest.raises(ValueError, match="no timestamps"):
        render_overlay(video_path, track, [], tmp_path / "out.mp4")

import subprocess
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from pipeline.ingest import VideoInfo, iter_frames, probe_video


def _make_clip(path: Path, size: str = "64x48", rate: int = 10, duration_s: int = 1) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={size}:rate={rate}:duration={duration_s}",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-y",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture
def clip_path(tmp_path: Path) -> Path:
    return _make_clip(tmp_path / "clip.mp4")


def test_probe_video_reads_metadata(clip_path: Path) -> None:
    info = probe_video(clip_path)
    assert isinstance(info, VideoInfo)
    assert info.width_px == 64
    assert info.height_px == 48
    assert info.fps == pytest.approx(10.0, rel=0.01)
    assert info.duration_s == pytest.approx(1.0, abs=0.05)
    assert info.frame_count == 10


def test_probe_video_rejects_non_video(tmp_path: Path) -> None:
    bogus = tmp_path / "notes.txt"
    bogus.write_text("not a video", encoding="utf-8")
    with pytest.raises(ValueError, match="not a decodable video"):
        probe_video(bogus)


def test_iter_frames_yields_rgb_frames_and_timestamps(clip_path: Path) -> None:
    frames = list(iter_frames(clip_path, 10.0))
    assert len(frames) == 10
    first_timestamp_s, first_frame = frames[0]
    assert first_timestamp_s == pytest.approx(0.0, abs=1e-6)
    assert isinstance(first_frame, np.ndarray)
    assert first_frame.shape == (48, 64, 3)
    assert first_frame.dtype == np.uint8
    timestamps = [timestamp_s for timestamp_s, _frame in frames]
    assert timestamps == pytest.approx([index * 0.1 for index in range(10)], abs=1e-3)


def test_iter_frames_reduces_fps_without_exceeding_source(clip_path: Path) -> None:
    reduced = list(iter_frames(clip_path, 5.0))
    assert len(reduced) == 5
    timestamps = [timestamp_s for timestamp_s, _frame in reduced]
    assert timestamps == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8], abs=1e-3)

    capped = list(iter_frames(clip_path, 30.0))
    assert len(capped) == 10


def test_iter_frames_rejects_invalid_target_fps(clip_path: Path) -> None:
    with pytest.raises(ValueError, match="target_fps"):
        list(iter_frames(clip_path, 0.0))


def test_iter_frames_dims_match_probe(clip_path: Path) -> None:
    info = probe_video(clip_path)
    _timestamp_s, frame = next(iter_frames(clip_path, info.fps))
    frame_array: NDArray[np.uint8] = frame
    assert frame_array.shape[:2] == (info.height_px, info.width_px)

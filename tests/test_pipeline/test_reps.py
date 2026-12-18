import numpy as np
import pytest
from numpy.typing import NDArray

from pipeline.reps import Rep, rep_tempo_s, split_reps


def _wave(
    rep_count: int,
    *,
    period_s: float = 2.0,
    amplitude: float = 60.0,
    baseline: float = 90.0,
    fps: float = 30.0,
    trailing_s: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """sine wave with rep_count full peak-valley-peak reps for extreme='min'."""
    duration_s = (rep_count + 0.5) * period_s + trailing_s
    frame_count = round(duration_s * fps) + 1
    timestamps_s: NDArray[np.float64] = np.arange(frame_count, dtype=np.float64) / fps
    signal: NDArray[np.float64] = baseline + amplitude * np.sin(
        2.0 * np.pi * timestamps_s / period_s
    )
    return signal, timestamps_s


def _top_wave(
    rep_count: int,
    *,
    period_s: float = 2.0,
    amplitude: float = 60.0,
    baseline: float = 90.0,
    fps: float = 30.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """sine wave with rep_count full top-valley-top reps starting and ending at the top."""
    frame_count = round(rep_count * period_s * fps) + 1
    timestamps_s: NDArray[np.float64] = np.arange(frame_count, dtype=np.float64) / fps
    signal: NDArray[np.float64] = baseline + amplitude * np.cos(
        2.0 * np.pi * timestamps_s / period_s
    )
    return signal, timestamps_s


def test_split_reps_min_finds_full_reps_and_sets_timestamps() -> None:
    signal, timestamps_s = _wave(3)

    reps = split_reps(signal, timestamps_s, min_prominence=30.0)

    assert len(reps) == 3
    assert [rep.index for rep in reps] == [0, 1, 2]
    for rep in reps:
        assert rep.start_idx < rep.bottom_idx < rep.end_idx
        assert rep.start_s == pytest.approx(timestamps_s[rep.start_idx])
        assert rep.bottom_s == pytest.approx(timestamps_s[rep.bottom_idx])
        assert rep.end_s == pytest.approx(timestamps_s[rep.end_idx])
        assert signal[rep.start_idx] == pytest.approx(150.0, abs=1e-9)
        assert signal[rep.bottom_idx] == pytest.approx(30.0, abs=1e-9)
        assert signal[rep.end_idx] == pytest.approx(150.0, abs=1e-9)


def test_split_reps_shares_boundary_frame_between_consecutive_reps() -> None:
    signal, timestamps_s = _wave(3)

    reps = split_reps(signal, timestamps_s, min_prominence=30.0)

    assert len(reps) == 3
    assert reps[0].end_idx == reps[1].start_idx
    assert reps[1].end_idx == reps[2].start_idx
    assert reps[0].end_idx < reps[1].bottom_idx < reps[1].end_idx


def test_split_reps_max_uses_peaks_as_extremes_and_valleys_as_boundaries() -> None:
    base_signal, timestamps_s = _wave(3)
    signal: NDArray[np.float64] = 180.0 - base_signal

    reps = split_reps(signal, timestamps_s, min_prominence=30.0, extreme="max")

    assert len(reps) == 3
    for rep in reps:
        assert rep.start_idx < rep.bottom_idx < rep.end_idx
        assert signal[rep.bottom_idx] == pytest.approx(150.0, abs=1e-9)
        assert signal[rep.start_idx] == pytest.approx(30.0, abs=1e-9)
        assert signal[rep.end_idx] == pytest.approx(30.0, abs=1e-9)


def test_split_reps_tolerates_noise_above_prominence() -> None:
    signal, timestamps_s = _wave(3)
    rng = np.random.default_rng(7)
    noisy_signal: NDArray[np.float64] = signal + rng.normal(0.0, 1.5, size=signal.shape)

    reps = split_reps(noisy_signal, timestamps_s, min_prominence=30.0)

    assert len(reps) == 3
    assert [rep.index for rep in reps] == [0, 1, 2]
    assert [rep.bottom_s for rep in reps] == pytest.approx([1.5, 3.5, 5.5], abs=0.1)


def test_split_reps_tolerates_nan_samples() -> None:
    signal, timestamps_s = _wave(3)
    signal[[10, 11, 60, 120, 180]] = np.nan

    reps = split_reps(signal, timestamps_s, min_prominence=30.0)

    assert len(reps) == 3
    for rep in reps:
        assert rep.start_idx < rep.bottom_idx < rep.end_idx
        assert not np.isnan(signal[rep.start_idx])
        assert not np.isnan(signal[rep.bottom_idx])
        assert not np.isnan(signal[rep.end_idx])
    assert [rep.bottom_s for rep in reps] == pytest.approx([1.5, 3.5, 5.5], abs=0.1)


def test_split_reps_rejects_sub_prominence_wiggles() -> None:
    timestamps_s: NDArray[np.float64] = np.arange(151, dtype=np.float64) / 30.0
    main_wave: NDArray[np.float64] = 90.0 + 60.0 * np.sin(2.0 * np.pi * timestamps_s / 2.0)
    wiggle: NDArray[np.float64] = 3.0 * np.sin(2.0 * np.pi * timestamps_s / 0.2)
    signal: NDArray[np.float64] = main_wave + wiggle

    filtered = split_reps(
        signal,
        timestamps_s,
        min_prominence=20.0,
        min_rep_duration_s=0.0,
    )
    unfiltered = split_reps(
        signal,
        timestamps_s,
        min_prominence=1.0,
        min_rep_duration_s=0.0,
    )

    assert len(filtered) == 2
    assert len(unfiltered) > len(filtered)


def test_split_reps_rejects_too_fast_short_reps() -> None:
    frame_count = round(2.0 * 30.0) + 1
    timestamps_s: NDArray[np.float64] = np.arange(frame_count, dtype=np.float64) / 30.0
    signal: NDArray[np.float64] = 90.0 + 60.0 * np.sin(2.0 * np.pi * timestamps_s / 0.4)

    rejected = split_reps(signal, timestamps_s, min_prominence=20.0)
    accepted = split_reps(
        signal,
        timestamps_s,
        min_prominence=20.0,
        min_rep_duration_s=0.3,
    )

    assert rejected == []
    assert len(accepted) == 4


def test_split_reps_drops_partial_rep_at_start() -> None:
    signal, timestamps_s = _wave(3)
    keep = timestamps_s >= 1.0

    reps = split_reps(signal[keep], timestamps_s[keep], min_prominence=30.0)

    assert len(reps) == 2
    assert [rep.index for rep in reps] == [0, 1]
    assert reps[0].start_s == pytest.approx(2.5, abs=0.05)


def test_split_reps_drops_partial_rep_at_end() -> None:
    signal, timestamps_s = _wave(2, trailing_s=0.8)

    reps = split_reps(signal, timestamps_s, min_prominence=30.0)

    assert len(reps) == 2
    assert reps[-1].end_s == pytest.approx(4.5, abs=0.05)


def test_split_reps_counts_rep_between_both_top_edges() -> None:
    signal, timestamps_s = _top_wave(1)

    reps = split_reps(signal, timestamps_s, min_prominence=30.0)

    assert len(reps) == 1
    rep = reps[0]
    assert rep.start_idx == 0
    assert rep.end_idx == len(timestamps_s) - 1
    assert rep.start_s == pytest.approx(0.0)
    assert rep.bottom_s == pytest.approx(1.0, abs=0.05)
    assert rep.end_s == pytest.approx(2.0)
    assert signal[rep.bottom_idx] == pytest.approx(30.0, abs=1e-9)


def test_split_reps_counts_both_top_edges_across_multiple_reps() -> None:
    signal, timestamps_s = _top_wave(2)

    reps = split_reps(signal, timestamps_s, min_prominence=30.0)

    assert len(reps) == 2
    assert reps[0].start_idx == 0
    assert reps[0].end_idx == reps[1].start_idx
    assert reps[1].end_idx == len(timestamps_s) - 1
    assert [rep.bottom_s for rep in reps] == pytest.approx([1.0, 3.0], abs=0.05)


def test_split_reps_counts_rep_starting_at_top_edge() -> None:
    timestamps_s: NDArray[np.float64] = np.arange(76, dtype=np.float64) / 30.0
    signal: NDArray[np.float64] = 90.0 + 60.0 * np.cos(2.0 * np.pi * timestamps_s / 2.0)

    reps = split_reps(signal, timestamps_s, min_prominence=30.0)

    assert len(reps) == 1
    rep = reps[0]
    assert rep.start_idx == 0
    assert rep.start_s == pytest.approx(0.0)
    assert rep.bottom_s == pytest.approx(1.0, abs=0.05)
    assert rep.end_s == pytest.approx(2.0, abs=0.05)


def test_split_reps_counts_rep_ending_at_top_edge() -> None:
    timestamps_s: NDArray[np.float64] = np.arange(76, dtype=np.float64) / 30.0
    signal: NDArray[np.float64] = 90.0 + 60.0 * np.sin(2.0 * np.pi * timestamps_s / 2.0)

    reps = split_reps(signal, timestamps_s, min_prominence=30.0)

    assert len(reps) == 1
    rep = reps[0]
    assert rep.start_s == pytest.approx(0.5, abs=0.05)
    assert rep.bottom_s == pytest.approx(1.5, abs=0.05)
    assert rep.end_idx == len(timestamps_s) - 1
    assert rep.end_s == pytest.approx(2.5, abs=0.05)


def test_split_reps_ignores_edge_frame_far_from_top() -> None:
    timestamps_s: NDArray[np.float64] = np.arange(61, dtype=np.float64) / 30.0
    signal: NDArray[np.float64] = 90.0 + 60.0 * np.cos(2.0 * np.pi * timestamps_s / 2.0)
    keep = timestamps_s >= 0.3

    reps = split_reps(signal[keep], timestamps_s[keep], min_prominence=30.0)

    assert reps == []


def test_split_reps_drops_unreturned_rep_at_end() -> None:
    timestamps_s: NDArray[np.float64] = np.arange(49, dtype=np.float64) / 30.0
    signal: NDArray[np.float64] = 90.0 + 60.0 * np.cos(2.0 * np.pi * timestamps_s / 2.0)

    reps = split_reps(signal, timestamps_s, min_prominence=30.0)

    assert reps == []


def test_split_reps_max_extreme_counts_top_edges() -> None:
    base_signal, timestamps_s = _top_wave(1)
    signal: NDArray[np.float64] = 180.0 - base_signal

    reps = split_reps(signal, timestamps_s, min_prominence=30.0, extreme="max")

    assert len(reps) == 1
    rep = reps[0]
    assert rep.start_idx == 0
    assert rep.end_idx == len(timestamps_s) - 1
    assert rep.bottom_s == pytest.approx(1.0, abs=0.05)
    assert signal[rep.bottom_idx] == pytest.approx(150.0, abs=1e-9)


def test_split_reps_requires_prominent_boundaries_without_extreme() -> None:
    timestamps_s: NDArray[np.float64] = np.arange(121, dtype=np.float64) / 30.0
    signal: NDArray[np.float64] = 90.0 + 5.0 * np.sin(2.0 * np.pi * timestamps_s / 2.0)

    reps = split_reps(signal, timestamps_s, min_prominence=20.0)

    assert reps == []


def test_split_reps_returns_empty_for_empty_signal() -> None:
    signal: NDArray[np.float64] = np.array([], dtype=np.float64)
    timestamps_s: NDArray[np.float64] = np.array([], dtype=np.float64)

    reps = split_reps(signal, timestamps_s, min_prominence=10.0)

    assert reps == []


def test_split_reps_rejects_all_nan_signal() -> None:
    timestamps_s: NDArray[np.float64] = np.arange(10, dtype=np.float64) / 30.0
    signal: NDArray[np.float64] = np.full(10, np.nan, dtype=np.float64)

    with pytest.raises(ValueError, match="no finite values"):
        split_reps(signal, timestamps_s, min_prominence=10.0)


def test_split_reps_rejects_mismatched_lengths() -> None:
    signal: NDArray[np.float64] = np.zeros(5, dtype=np.float64)
    timestamps_s: NDArray[np.float64] = np.arange(4, dtype=np.float64)

    with pytest.raises(ValueError, match="length"):
        split_reps(signal, timestamps_s, min_prominence=10.0)


def test_split_reps_rejects_non_increasing_timestamps() -> None:
    signal: NDArray[np.float64] = np.zeros(4, dtype=np.float64)
    timestamps_s: NDArray[np.float64] = np.array([0.0, 1.0, 1.0, 2.0])

    with pytest.raises(ValueError, match="strictly increasing"):
        split_reps(signal, timestamps_s, min_prominence=10.0)


def test_split_reps_rejects_non_positive_prominence() -> None:
    signal: NDArray[np.float64] = np.zeros(4, dtype=np.float64)
    timestamps_s: NDArray[np.float64] = np.arange(4, dtype=np.float64)

    with pytest.raises(ValueError, match="min_prominence"):
        split_reps(signal, timestamps_s, min_prominence=0.0)


def test_split_reps_rejects_negative_min_duration() -> None:
    signal: NDArray[np.float64] = np.zeros(4, dtype=np.float64)
    timestamps_s: NDArray[np.float64] = np.arange(4, dtype=np.float64)

    with pytest.raises(ValueError, match="min_rep_duration_s"):
        split_reps(signal, timestamps_s, min_prominence=1.0, min_rep_duration_s=-0.1)


def test_split_reps_rejects_two_dimensional_signal() -> None:
    signal: NDArray[np.float64] = np.zeros((4, 2), dtype=np.float64)
    timestamps_s: NDArray[np.float64] = np.arange(4, dtype=np.float64)

    with pytest.raises(ValueError, match="one-dimensional"):
        split_reps(signal, timestamps_s, min_prominence=1.0)


def test_rep_tempo_s_returns_descent_and_ascent_durations() -> None:
    rep = Rep(
        index=0,
        start_idx=10,
        bottom_idx=22,
        end_idx=37,
        start_s=1.0,
        bottom_s=2.2,
        end_s=3.7,
    )

    descent_s, ascent_s = rep_tempo_s(rep)

    assert descent_s == pytest.approx(1.2)
    assert ascent_s == pytest.approx(1.5)

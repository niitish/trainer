"""shared rep splitter on joint-angle peaks and valleys."""

import itertools
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

# first/last frame counts as a rep boundary when it sits within this fraction
# of the boundary-to-extreme range from the signal's top (max for extreme="min").
EDGE_TOP_TOLERANCE_FRACTION = 0.1


@dataclass(frozen=True)
class Rep:
    """one repetition; indices refer to the sampled frames of a PoseTrack."""

    index: int
    start_idx: int
    bottom_idx: int  # frame of the extreme point (deepest squat, lowest push-up, top of pull-up)
    end_idx: int
    start_s: float
    bottom_s: float
    end_s: float


def split_reps(
    signal: NDArray[np.float64],
    timestamps_s: NDArray[np.float64],
    *,
    min_prominence: float,
    min_rep_duration_s: float = 0.8,
    extreme: Literal["min", "max"] = "min",
) -> list[Rep]:
    """split a per-frame angle or height signal into full reps.

    a rep is start-peak -> extreme -> end-peak, where extreme is a valley for
    extreme="min" and a peak for extreme="max". nan samples are linearly
    interpolated. the first or last frame can serve as an end boundary when its
    value is within EDGE_TOP_TOLERANCE_FRACTION of the signal range from the
    top, so clips that begin or end at the top count their edge reps; partial
    reps at the start or end are dropped.
    """
    values: NDArray[np.float64] = np.asarray(signal, dtype=np.float64)
    times: NDArray[np.float64] = np.asarray(timestamps_s, dtype=np.float64)
    _validate_inputs(values, times, min_prominence, min_rep_duration_s)
    if values.size == 0:
        return []

    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("signal has no finite values")
    if not finite.all():
        values = np.asarray(
            np.interp(times, times[finite], values[finite]),
            dtype=np.float64,
        )

    if extreme == "min":
        boundary_is_max = True
    elif extreme == "max":
        boundary_is_max = False
    else:
        raise ValueError(f"extreme must be 'min' or 'max', got {extreme!r}")

    boundaries = [
        index
        for index in _local_extrema(values, find_maxima=boundary_is_max)
        if _prominence(values, index, find_maxima=boundary_is_max) >= min_prominence
    ]
    boundaries = _with_edge_boundaries(values, boundaries, boundary_is_max=boundary_is_max)
    extremes = [
        index
        for index in _local_extrema(values, find_maxima=not boundary_is_max)
        if _prominence(values, index, find_maxima=not boundary_is_max) >= min_prominence
    ]

    reps: list[Rep] = []
    extreme_cursor = 0
    for left_boundary, right_boundary in itertools.pairwise(boundaries):
        while extreme_cursor < len(extremes) and extremes[extreme_cursor] <= left_boundary:
            extreme_cursor += 1
        candidates: list[int] = []
        while extreme_cursor < len(extremes) and extremes[extreme_cursor] < right_boundary:
            candidates.append(extremes[extreme_cursor])
            extreme_cursor += 1
        if not candidates:
            continue
        if extreme == "min":
            bottom_idx = min(candidates, key=lambda candidate: float(values[candidate]))
        else:
            bottom_idx = max(candidates, key=lambda candidate: float(values[candidate]))
        start_s = float(times[left_boundary])
        bottom_s = float(times[bottom_idx])
        end_s = float(times[right_boundary])
        if end_s - start_s < min_rep_duration_s:
            continue
        reps.append(
            Rep(
                index=len(reps),
                start_idx=left_boundary,
                bottom_idx=bottom_idx,
                end_idx=right_boundary,
                start_s=start_s,
                bottom_s=bottom_s,
                end_s=end_s,
            )
        )
    return reps


def rep_tempo_s(rep: Rep) -> tuple[float, float]:
    """return (descent_s, ascent_s) from start-peak to extreme to end-peak."""
    return rep.bottom_s - rep.start_s, rep.end_s - rep.bottom_s


def _validate_inputs(
    signal: NDArray[np.float64],
    timestamps_s: NDArray[np.float64],
    min_prominence: float,
    min_rep_duration_s: float,
) -> None:
    if signal.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    if timestamps_s.ndim != 1:
        raise ValueError("timestamps_s must be one-dimensional")
    if signal.shape[0] != timestamps_s.shape[0]:
        raise ValueError("timestamps_s length must match signal length")
    if not np.all(np.isfinite(timestamps_s)):
        raise ValueError("timestamps_s must be finite")
    if timestamps_s.size > 1 and np.any(np.diff(timestamps_s) <= 0.0):
        raise ValueError("timestamps_s must be strictly increasing")
    if not math.isfinite(min_prominence) or min_prominence <= 0.0:
        raise ValueError(f"min_prominence must be positive, got {min_prominence}")
    if not math.isfinite(min_rep_duration_s) or min_rep_duration_s < 0.0:
        raise ValueError(f"min_rep_duration_s must be non-negative, got {min_rep_duration_s}")


def _local_extrema(values: NDArray[np.float64], *, find_maxima: bool) -> list[int]:
    """find interior local extrema, collapsing equal-value plateaus to a center frame."""
    oriented = values if find_maxima else -values
    count = oriented.size
    extrema: list[int] = []
    index = 1
    while index < count - 1:
        if oriented[index] <= oriented[index - 1]:
            index += 1
            continue
        end = index
        while end + 1 < count and oriented[end + 1] == oriented[index]:
            end += 1
        if end + 1 < count and oriented[end + 1] < oriented[index]:
            extrema.append((index + end) // 2)
        index = end + 1
    return extrema


def _with_edge_boundaries(
    values: NDArray[np.float64],
    boundaries: list[int],
    *,
    boundary_is_max: bool,
) -> list[int]:
    """let first/last frames act as boundaries when they sit near the signal top."""
    if values.size == 0:
        return boundaries
    if boundary_is_max:
        top_value = float(np.max(values))
        opposite_value = float(np.min(values))
    else:
        top_value = float(np.min(values))
        opposite_value = float(np.max(values))
    tolerance = EDGE_TOP_TOLERANCE_FRACTION * abs(top_value - opposite_value)
    boundary_set = set(boundaries)
    result = list(boundaries)
    for index in (0, values.size - 1):
        if index in boundary_set:
            continue
        if abs(float(values[index]) - top_value) <= tolerance:
            result.append(index)
            boundary_set.add(index)
    result.sort()
    return result


def _prominence(values: NDArray[np.float64], index: int, *, find_maxima: bool) -> float:
    """topographic prominence of an extremum computed with plain numpy loops."""
    oriented = values if find_maxima else -values
    peak_value = float(oriented[index])
    left_base = peak_value
    cursor = index - 1
    while cursor >= 0 and float(oriented[cursor]) <= peak_value:
        left_base = min(left_base, float(oriented[cursor]))
        cursor -= 1
    right_base = peak_value
    cursor = index + 1
    count = oriented.size
    while cursor < count and float(oriented[cursor]) <= peak_value:
        right_base = min(right_base, float(oriented[cursor]))
        cursor += 1
    return peak_value - max(left_base, right_base)

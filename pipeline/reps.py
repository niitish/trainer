"""shared rep splitter on joint-angle peaks and valleys."""

from dataclasses import dataclass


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

"""exercise registry: look up an exercise implementation by name."""

from pipeline.exercises.base import Exercise
from pipeline.exercises.pullup import Pullup
from pipeline.exercises.pushup import Pushup
from pipeline.exercises.squat import Squat

EXERCISE_NAMES: tuple[str, ...] = ("squat", "pushup", "pullup")


def get_exercise(name: str) -> Exercise:
    """return the exercise implementation registered under a name."""
    match name:
        case "squat":
            return Squat()
        case "pushup":
            return Pushup()
        case "pullup":
            return Pullup()
        case _:
            valid_names = ", ".join(EXERCISE_NAMES)
            raise ValueError(f"unknown exercise {name!r}; valid names: {valid_names}")

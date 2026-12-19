"""tests for the static web frontend."""

from pathlib import Path

APP_JS_PATH = Path(__file__).resolve().parents[1] / "web" / "app.js"


def test_rep_list_displays_one_based_numbers_and_seeks_by_start_s() -> None:
    script = APP_JS_PATH.read_text(encoding="utf-8")

    assert "numericIndex + 1" in script
    assert "position + 1" in script
    assert "seekVideo(Number(rep.start_s))" in script

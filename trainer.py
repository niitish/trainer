"""command-line entry point: python -m trainer videos/squat.mp4."""

import argparse
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trainer",
        description="Analyze a workout video and grade each rep.",
    )
    parser.add_argument("video", type=Path, help="Path to the workout video.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.video.is_file():
        print(f"error: video not found: {args.video}")
        return 1
    print(f"error: pipeline is not implemented yet ({args.video})")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

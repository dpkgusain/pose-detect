"""Command-line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from yoga_analyzer.config import DEFAULT_MIN_VISIBILITY, DEFAULT_SAMPLE_FPS
from yoga_analyzer.logging_setup import setup_logging
from yoga_analyzer.pipeline import format_result, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze a yoga pose from a local video: extract landmarks, "
            "calculate measurements, and optionally ask an LLM for feedback."
        )
    )
    parser.add_argument("--video", help="Path to a local video file")
    parser.add_argument(
        "--pose",
        required=True,
        help='Intended yoga pose name, for example: "Warrior II"',
    )
    parser.add_argument(
        "--stage",
        choices=("landmarks", "measurements", "llm", "full"),
        default="full",
        help="Run one pipeline stage or the complete evaluation (default: full)",
    )
    parser.add_argument(
        "--measurements",
        help="JSON measurements file used by --stage llm",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=DEFAULT_SAMPLE_FPS,
        help=f"Frames to analyze per second (default: {DEFAULT_SAMPLE_FPS})",
    )
    parser.add_argument(
        "--min-visibility",
        type=float,
        default=DEFAULT_MIN_VISIBILITY,
        help=f"Minimum landmark visibility to keep a frame (default: {DEFAULT_MIN_VISIBILITY})",
    )
    parser.add_argument(
        "--model",
        choices=("lite", "full", "heavy"),
        default="lite",
        help="MediaPipe pose model size (default: lite)",
    )
    parser.add_argument(
        "--output-dir",
        help="Optional directory to write JSON artifacts",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(verbose=args.verbose)

    try:
        result = run_pipeline(
            pose_name=args.pose,
            video_path=args.video,
            measurements_path=args.measurements,
            stage=args.stage,
            sample_fps=args.sample_fps,
            min_visibility=args.min_visibility,
            model_name=args.model,
            output_dir=args.output_dir,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if args.verbose:
            raise
        return 1

    print(format_result(result))
    if args.output_dir:
        print(f"JSON artifacts written to {Path(args.output_dir).resolve()}")
    return 0

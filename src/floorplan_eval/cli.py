"""Command-line interface for floorplan-eval.

Usage::

    floorplan-eval evaluate --pred prediction.json --truth ground_truth.json
    floorplan-eval evaluate --pred pred.json --truth gt.json --format json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from floorplan_eval.metrics import (
    doors_windows_f1,
    rooms_match,
    walls_iou,
)
from floorplan_eval.report import format_report
from floorplan_eval.schema import load_floorplan


def _cmd_evaluate(args: argparse.Namespace) -> int:
    pred = load_floorplan(args.pred)
    truth = load_floorplan(args.truth)

    results = {
        "walls": walls_iou(pred, truth),
        "doors_windows": doors_windows_f1(pred, truth, match_radius=args.match_radius),
        "rooms": rooms_match(pred, truth),
    }
    print(format_report(results, output_format=args.format))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="floorplan-eval",
        description="Evaluate floor plan detection predictions against ground truth.",
    )
    subs = parser.add_subparsers(dest="cmd", required=True)

    p_eval = subs.add_parser("evaluate", help="Run evaluation on a pred/truth pair.")
    p_eval.add_argument("--pred", type=Path, required=True,
                        help="Path to prediction JSON (Floorplan schema).")
    p_eval.add_argument("--truth", type=Path, required=True,
                        help="Path to ground-truth JSON (Floorplan schema).")
    p_eval.add_argument("--match-radius", type=float, default=20.0,
                        help="Pixel radius for door/window match (default 20).")
    p_eval.add_argument("--format", choices=["markdown", "json"], default="markdown")
    p_eval.set_defaults(func=_cmd_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

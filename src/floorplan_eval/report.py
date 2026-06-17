"""Format evaluation results as a markdown or JSON report."""

from __future__ import annotations

import json
from typing import Dict


def format_report(results: Dict, output_format: str = "markdown") -> str:
    """Format an evaluation result dict as a human-readable report.

    Parameters
    ----------
    results : dict
        Output dict with keys ``walls``, ``doors_windows``, ``rooms``.
    output_format : str
        ``"markdown"`` (default) or ``"json"``.
    """
    if output_format == "json":
        return json.dumps(results, indent=2)

    walls = results.get("walls", {})
    dw = results.get("doors_windows", {})
    rooms = results.get("rooms", {})

    lines = ["# Floor plan detection — evaluation report", ""]

    lines.append("## Walls")
    lines.append("")
    lines.append(f"- Mean IoU: **{walls.get('mean_iou', 0):.3f}**")
    lines.append(f"- Matched: {walls.get('matched', 0)}")
    lines.append(f"- Unmatched: {walls.get('unmatched', 0)}")
    lines.append("")

    lines.append("## Doors and windows")
    lines.append("")
    lines.append("| Type | Precision | Recall | F1 | TP | FP | FN |")
    lines.append("|---|---|---|---|---|---|---|")
    for kind in ("door", "window"):
        m = dw.get(kind, {})
        lines.append(
            f"| {kind} | {m.get('precision', 0):.3f} | "
            f"{m.get('recall', 0):.3f} | {m.get('f1', 0):.3f} | "
            f"{m.get('tp', 0)} | {m.get('fp', 0)} | {m.get('fn', 0)} |"
        )
    lines.append("")

    lines.append("## Rooms")
    lines.append("")
    lines.append(f"- Mean IoU: **{rooms.get('mean_iou', 0):.3f}**")
    lines.append(f"- Matched: {rooms.get('matched', 0)}")
    lines.append(f"- Unmatched: {rooms.get('unmatched', 0)}")
    lines.append("")

    return "\n".join(lines)

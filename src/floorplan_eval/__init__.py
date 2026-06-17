"""floorplan-eval — evaluation toolkit for floor plan detection models.

A standardized way to measure how well a floor plan detection model
identifies walls, doors, windows, and rooms in a 2D plan. Reports IoU
on wall segments, precision/recall/F1 on opening detections, and
polygon-overlap matching on rooms.

Schema-agnostic: works on any model's predictions as long as they're
expressed in the simple JSON schema documented in the README.
"""

from floorplan_eval.metrics import (
    doors_windows_f1,
    rooms_match,
    walls_iou,
)
from floorplan_eval.report import format_report
from floorplan_eval.schema import (
    DoorOrWindow,
    Floorplan,
    Room,
    Wall,
    load_floorplan,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DoorOrWindow",
    "Floorplan",
    "Room",
    "Wall",
    "doors_windows_f1",
    "format_report",
    "load_floorplan",
    "rooms_match",
    "walls_iou",
]

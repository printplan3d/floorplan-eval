"""Schema definitions and JSON loaders for floor plan annotations.

The library uses a deliberately small JSON schema so any detection model
can adopt it with a thin adapter rather than rewriting evaluation code.
See the README for the full schema documentation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

Point = Tuple[float, float]
PathLike = Union[str, Path]


@dataclass
class Wall:
    """A wall represented as a line segment between two endpoints."""

    start: Point
    end: Point
    thickness: float = 1.0  # buffer width in pixels for IoU calculation

    @classmethod
    def from_dict(cls, d: dict) -> "Wall":
        return cls(
            start=tuple(d["start"]),
            end=tuple(d["end"]),
            thickness=float(d.get("thickness", 1.0)),
        )


@dataclass
class DoorOrWindow:
    """A door or window with a position and optional width."""

    type: str  # "door" or "window"
    position: Point
    width: float = 0.0  # 0 if just a point landmark

    @classmethod
    def from_dict(cls, d: dict) -> "DoorOrWindow":
        return cls(
            type=str(d["type"]),
            position=tuple(d["position"]),
            width=float(d.get("width", 0.0)),
        )


@dataclass
class Room:
    """A room represented as a closed polygon."""

    polygon: List[Point]
    label: Optional[str] = None  # e.g. "kitchen", "bedroom", optional

    @classmethod
    def from_dict(cls, d: dict) -> "Room":
        return cls(
            polygon=[tuple(p) for p in d["polygon"]],
            label=d.get("label"),
        )


@dataclass
class Floorplan:
    """A full floor plan annotation — ground truth or prediction."""

    walls: List[Wall] = field(default_factory=list)
    doors_windows: List[DoorOrWindow] = field(default_factory=list)
    rooms: List[Room] = field(default_factory=list)
    image_size: Optional[Tuple[int, int]] = None  # (width, height) in px

    @classmethod
    def from_dict(cls, d: dict) -> "Floorplan":
        size = d.get("image_size")
        return cls(
            walls=[Wall.from_dict(w) for w in d.get("walls", [])],
            doors_windows=[DoorOrWindow.from_dict(o) for o in d.get("doors_windows", [])],
            rooms=[Room.from_dict(r) for r in d.get("rooms", [])],
            image_size=tuple(size) if size else None,
        )


def load_floorplan(path: PathLike) -> Floorplan:
    """Load a Floorplan annotation from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return Floorplan.from_dict(json.load(f))

"""Smoke tests for floorplan-eval metrics.

Built-in toy floor plans verify each metric end-to-end without needing
external fixture data.
"""

from floorplan_eval.metrics import (
    doors_windows_f1,
    rooms_match,
    walls_iou,
)
from floorplan_eval.schema import DoorOrWindow, Floorplan, Room, Wall


def _square_room() -> Floorplan:
    return Floorplan(
        walls=[
            Wall(start=(0, 0), end=(10, 0), thickness=1),
            Wall(start=(10, 0), end=(10, 10), thickness=1),
            Wall(start=(10, 10), end=(0, 10), thickness=1),
            Wall(start=(0, 10), end=(0, 0), thickness=1),
        ],
        doors_windows=[
            DoorOrWindow(type="door", position=(5, 0)),
            DoorOrWindow(type="window", position=(10, 5)),
        ],
        rooms=[
            Room(polygon=[(0, 0), (10, 0), (10, 10), (0, 10)], label="main"),
        ],
    )


def test_walls_perfect_match():
    gt = _square_room()
    pred = _square_room()
    out = walls_iou(pred, gt)
    assert out["mean_iou"] > 0.9
    assert out["unmatched"] == 0


def test_walls_no_overlap_returns_low_iou():
    gt = _square_room()
    pred = Floorplan(walls=[
        Wall(start=(100, 100), end=(110, 100), thickness=1),
    ])
    out = walls_iou(pred, gt)
    assert out["mean_iou"] < 0.1


def test_doors_perfect_match():
    gt = _square_room()
    pred = _square_room()
    out = doors_windows_f1(pred, gt)
    assert out["door"]["f1"] == 1.0
    assert out["window"]["f1"] == 1.0


def test_doors_missing_drops_recall():
    gt = _square_room()
    pred = Floorplan(walls=[], doors_windows=[
        DoorOrWindow(type="door", position=(5, 0)),  # only door, missing window
    ], rooms=[])
    out = doors_windows_f1(pred, gt)
    assert out["door"]["f1"] == 1.0
    assert out["window"]["recall"] == 0.0


def test_rooms_perfect_match():
    gt = _square_room()
    pred = _square_room()
    out = rooms_match(pred, gt)
    assert out["mean_iou"] > 0.99


def test_rooms_partial_overlap_drops_iou():
    gt = _square_room()
    pred = Floorplan(rooms=[
        Room(polygon=[(5, 5), (15, 5), (15, 15), (5, 15)], label="shifted"),
    ])
    out = rooms_match(pred, gt)
    # 5×5 intersection over 175 union ≈ 0.143
    assert 0.1 < out["mean_iou"] < 0.2

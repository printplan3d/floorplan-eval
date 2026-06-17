"""Evaluation metrics for floor plan detection.

Three core metrics:

  walls_iou(pred, gt)        — average IoU between matched wall segments
  doors_windows_f1(pred, gt) — precision / recall / F1 on door+window detections
  rooms_match(pred, gt)      — IoU on best-matched room polygons

All metrics return dictionaries so they can be aggregated into a single
report.
"""

from __future__ import annotations

from typing import Dict, List

from shapely.geometry import LineString, Point as ShapelyPoint, Polygon

from floorplan_eval.schema import DoorOrWindow, Floorplan, Room, Wall


# ---------------------------------------------------------------------------
# Walls — average IoU over buffered line segments
# ---------------------------------------------------------------------------

def _wall_to_buffered_polygon(wall: Wall) -> Polygon:
    """Convert a wall (segment + thickness) to a rectangular polygon for IoU."""
    line = LineString([wall.start, wall.end])
    return line.buffer(wall.thickness / 2.0, cap_style=2)  # 2 = flat cap


def _segment_iou(a: Polygon, b: Polygon) -> float:
    if a.is_empty or b.is_empty:
        return 0.0
    inter = a.intersection(b).area
    union = a.union(b).area
    return float(inter / union) if union > 0 else 0.0


def walls_iou(predicted: Floorplan, ground_truth: Floorplan) -> Dict[str, float]:
    """Compute average IoU on walls.

    Each predicted wall is greedily matched to its closest ground-truth wall
    (by centroid distance), then IoU between the buffered polygons is
    computed. Unmatched walls contribute 0 to the average.
    """
    pred_polys = [_wall_to_buffered_polygon(w) for w in predicted.walls]
    gt_polys = [_wall_to_buffered_polygon(w) for w in ground_truth.walls]
    n_max = max(len(pred_polys), len(gt_polys))
    if n_max == 0:
        return {"mean_iou": 1.0, "matched": 0, "unmatched": 0}

    if not pred_polys or not gt_polys:
        return {"mean_iou": 0.0, "matched": 0, "unmatched": n_max}

    matched_iou: List[float] = []
    used_gt: set = set()
    for p in pred_polys:
        p_center = p.centroid
        best_iou = 0.0
        best_idx = -1
        for i, g in enumerate(gt_polys):
            if i in used_gt:
                continue
            dist = p_center.distance(g.centroid)
            if dist > max(p.length, g.length):
                continue  # too far to be a match
            iou = _segment_iou(p, g)
            if iou > best_iou:
                best_iou = iou
                best_idx = i
        if best_idx >= 0:
            used_gt.add(best_idx)
        matched_iou.append(best_iou)

    unmatched = len(gt_polys) - len(used_gt)
    total = matched_iou + [0.0] * unmatched
    return {
        "mean_iou": float(sum(total) / len(total)),
        "matched": int(len(used_gt)),
        "unmatched": int(unmatched),
    }


# ---------------------------------------------------------------------------
# Doors + windows — precision / recall / F1 by proximity match
# ---------------------------------------------------------------------------

def doors_windows_f1(
    predicted: Floorplan,
    ground_truth: Floorplan,
    match_radius: float = 20.0,
) -> Dict[str, Dict[str, float]]:
    """Compute precision, recall, F1 separately for doors and windows.

    A predicted opening counts as a true positive if there is a ground-truth
    opening of the same type within ``match_radius`` pixels.
    """
    results: Dict[str, Dict[str, float]] = {}
    for kind in ("door", "window"):
        preds = [o for o in predicted.doors_windows if o.type == kind]
        gts = [o for o in ground_truth.doors_windows if o.type == kind]

        if not preds and not gts:
            results[kind] = {"precision": 1.0, "recall": 1.0, "f1": 1.0,
                             "tp": 0, "fp": 0, "fn": 0}
            continue

        tp = 0
        used_gt: set = set()
        for p in preds:
            p_pt = ShapelyPoint(p.position)
            for i, g in enumerate(gts):
                if i in used_gt:
                    continue
                if p_pt.distance(ShapelyPoint(g.position)) <= match_radius:
                    tp += 1
                    used_gt.add(i)
                    break

        fp = len(preds) - tp
        fn = len(gts) - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) else 0.0
        )

        results[kind] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }

    return results


# ---------------------------------------------------------------------------
# Rooms — polygon IoU with greedy 1:1 matching
# ---------------------------------------------------------------------------

def _room_to_polygon(room: Room) -> Polygon:
    poly = Polygon(room.polygon)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def rooms_match(predicted: Floorplan, ground_truth: Floorplan) -> Dict[str, float]:
    """Compute mean IoU over best-matched room polygons."""
    pred_polys = [_room_to_polygon(r) for r in predicted.rooms]
    gt_polys = [_room_to_polygon(r) for r in ground_truth.rooms]
    n_max = max(len(pred_polys), len(gt_polys))
    if n_max == 0:
        return {"mean_iou": 1.0, "matched": 0, "unmatched": 0}
    if not pred_polys or not gt_polys:
        return {"mean_iou": 0.0, "matched": 0, "unmatched": n_max}

    matched_iou: List[float] = []
    used_gt: set = set()
    for p in pred_polys:
        best_iou = 0.0
        best_idx = -1
        for i, g in enumerate(gt_polys):
            if i in used_gt:
                continue
            iou = _segment_iou(p, g)
            if iou > best_iou:
                best_iou = iou
                best_idx = i
        if best_idx >= 0:
            used_gt.add(best_idx)
        matched_iou.append(best_iou)

    unmatched = len(gt_polys) - len(used_gt)
    total = matched_iou + [0.0] * unmatched
    return {
        "mean_iou": float(sum(total) / len(total)),
        "matched": int(len(used_gt)),
        "unmatched": int(unmatched),
    }

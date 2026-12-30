"""GT annotation and artificial-mask helpers shared by both conditions."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from detection.pro_handbook.thesis import roc_experiment

from .plan import IOU_BINS


@dataclass(frozen=True)
class MaskResult:
    gt_mask: np.ndarray
    artificial_mask: np.ndarray
    actual_iou: float
    parameters: dict[str, Any]
    attempts: int


def mask_sha256(mask: np.ndarray) -> str:
    data = np.ascontiguousarray(np.asarray(mask, dtype=np.uint8)).tobytes()
    return hashlib.sha256(data).hexdigest()


def in_assigned_bin(value: float, bin_id: int) -> bool:
    low, high, inclusive = IOU_BINS[int(bin_id)]
    return low <= float(value) <= high if inclusive else low <= float(value) < high


def annotate_storage_space(
    rgb_bgr: np.ndarray,
    *,
    annotator: Callable[..., list[list[int]]] = roc_experiment.annotate_polygon_8,
) -> tuple[list[list[int]], np.ndarray]:
    """Reuse retrieval ROC's eight-point UI in original image coordinates."""
    points = annotator(rgb_bgr, title="Storage-space GT: 8 points")
    if len(points) != 8:
        raise ValueError(f"storage-space GT requires exactly 8 points: {len(points)}")
    height, width = np.asarray(rgb_bgr).shape[:2]
    for point in points:
        if len(point) != 2 or not (0 <= int(point[0]) < width and 0 <= int(point[1]) < height):
            raise ValueError(f"GT point is outside original RGB coordinates: {point}")
    return points, roc_experiment.polygon_mask((height, width), points)


def generate_assigned_mask(
    gt_mask: np.ndarray,
    *,
    error_type: str,
    bin_id: int,
    seed: int,
    max_attempts: int = 5000,
) -> MaskResult:
    generated = roc_experiment.generate_for_bin(
        np.asarray(gt_mask, dtype=bool),
        str(error_type),
        int(bin_id),
        int(seed),
        max_attempts=int(max_attempts),
    )
    actual = roc_experiment.mask_iou(gt_mask, generated.mask)
    if not in_assigned_bin(actual, int(bin_id)):
        raise AssertionError(
            f"generated IoU {actual:.12f} escaped assigned bin {bin_id}"
        )
    return MaskResult(
        gt_mask=np.asarray(gt_mask, dtype=bool).copy(),
        artificial_mask=np.asarray(generated.mask, dtype=bool).copy(),
        actual_iou=float(actual),
        parameters=dict(generated.parameters),
        attempts=int(generated.attempts),
    )


def save_mask_artifacts(
    directory: Path,
    rgb_bgr: np.ndarray,
    points: list[list[int]],
    result: MaskResult,
) -> dict[str, str]:
    generated = roc_experiment.ArtificialMaskResult(
        mask=result.artificial_mask,
        iou=result.actual_iou,
        parameters={
            **result.parameters,
            "gt_mask_sha256": mask_sha256(result.gt_mask),
            "artificial_mask_sha256": mask_sha256(result.artificial_mask),
            "actual_iou_recomputed": result.actual_iou,
        },
        attempts=result.attempts,
    )
    return roc_experiment.save_mask_artifacts(
        directory,
        np.asarray(rgb_bgr, dtype=np.uint8),
        result.gt_mask,
        result.artificial_mask,
        points,
        generated,
    )

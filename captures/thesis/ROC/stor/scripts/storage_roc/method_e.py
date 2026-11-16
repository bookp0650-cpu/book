"""Method-E policy: RANSAC exclusion only, never GT/mask correction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class MethodEDecision:
    condition: str
    executed: bool
    detected_indices: tuple[int, ...]
    ransac_excluded_indices: tuple[int, ...]
    false_positive: bool
    gt_modified: bool
    artificial_mask_modified: bool
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "executed": self.executed,
            "detected_indices": list(self.detected_indices),
            "ransac_excluded_indices": list(self.ransac_excluded_indices),
            "false_positive": self.false_positive,
            "gt_modified": self.gt_modified,
            "artificial_mask_modified": self.artificial_mask_modified,
            "reason": self.reason,
        }


def decide_ransac_exclusion(
    *,
    condition: str,
    detected_indices: Iterable[int],
    detection_executed: bool,
    detection_validated_for_exclusion: bool,
) -> MethodEDecision:
    """Fail closed for Without false positives and unvalidated detections."""
    if condition not in {"without_held_book", "with_held_book"}:
        raise ValueError(f"unknown condition: {condition}")
    detected = tuple(sorted({int(index) for index in detected_indices}))
    if not detection_executed:
        raise RuntimeError("Method E must execute in both storage ROC conditions")
    false_positive = condition == "without_held_book" and bool(detected)
    if false_positive:
        excluded: tuple[int, ...] = ()
        reason = "Without Method-E positive recorded as false positive; no RANSAC exclusion"
    elif detected and detection_validated_for_exclusion:
        excluded = detected
        reason = "validated Method-E detections used only for RANSAC point exclusion"
    elif detected:
        excluded = ()
        reason = "Method-E detections were not validated; exclusion suppressed"
    else:
        excluded = ()
        reason = "Method E executed and detected no held book"
    return MethodEDecision(
        condition=condition,
        executed=True,
        detected_indices=detected,
        ransac_excluded_indices=excluded,
        false_positive=false_positive,
        gt_modified=False,
        artificial_mask_modified=False,
        reason=reason,
    )


def exclude_ransac_points(
    point_instance_ids: np.ndarray,
    decision: MethodEDecision,
) -> np.ndarray:
    """Return a keep mask; this function cannot receive or alter a GT mask."""
    ids = np.asarray(point_instance_ids)
    keep = np.ones(ids.shape, dtype=bool)
    for index in decision.ransac_excluded_indices:
        keep &= ids != int(index)
    return keep

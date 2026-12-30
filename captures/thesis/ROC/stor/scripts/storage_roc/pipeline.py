"""Condition-independent storage ROC orchestration.

The adapter owns current capture/recognition and 1011 motion. This module owns experiment order,
freezing, GT, controlled error, and result invariants.  Both conditions call
the same function; the condition only describes whether a book is present at
capture time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from .masks import (
    MaskResult,
    annotate_storage_space,
    generate_assigned_mask,
    save_mask_artifacts,
)
from .method_e import MethodEDecision, decide_ransac_exclusion


@dataclass(frozen=True)
class ViewCandidate:
    view_id: str
    pose_id: str
    rgb_bgr: np.ndarray
    normal_candidate_id: str | None
    usable: bool
    method_e_executed: bool
    method_e_detected_indices: tuple[int, ...] = ()
    method_e_validated_for_exclusion: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FrozenSelection:
    view_id: str
    pose_id: str
    normal_candidate_id: str
    selected_before_gt: bool = True


@dataclass(frozen=True)
class ArtificialGeometry:
    usable: bool
    target_position: Any
    target_orientation: Any
    metadata: dict[str, Any] = field(default_factory=dict)


class StorageRocAdapter(Protocol):
    """Narrow adapter around current recognition and the 1011 motion flow."""

    def prepare_capture(self, row: dict[str, str]) -> None: ...

    def capture_and_recognize(
        self, view_id: str, row: dict[str, str]
    ) -> ViewCandidate: ...

    def select_normal_candidate(
        self, candidates: Sequence[ViewCandidate], row: dict[str, str]
    ) -> FrozenSelection: ...

    def recalculate_from_artificial_mask(
        self,
        selected: FrozenSelection,
        candidate: ViewCandidate,
        mask: np.ndarray,
        method_e: MethodEDecision,
        row: dict[str, str],
    ) -> ArtificialGeometry: ...

    def prepare_book_for_insertion_after_without_capture(
        self, row: dict[str, str]
    ) -> None: ...

    def execute_1011_storage_motion(
        self,
        selected: FrozenSelection,
        geometry: ArtificialGeometry,
        row: dict[str, str],
    ) -> dict[str, Any]: ...


def required_view_ids(candidates: Sequence[ViewCandidate]) -> tuple[str, ...]:
    """Current common rule: view1/view2, then view3 iff both are unusable."""
    if len(candidates) < 2:
        return ("view1", "view2")
    return ("view3",) if not any(item.usable for item in candidates[:2]) else ()


def run_trial(
    row: dict[str, str],
    adapter: StorageRocAdapter,
    *,
    annotator: Callable[..., list[list[int]]] | None = None,
    max_mask_attempts: int = 5000,
    execute_motion: bool = True,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the shared With/Without pipeline with frozen normal selection."""
    condition = row["condition"]
    if condition not in {"without_held_book", "with_held_book"}:
        raise ValueError(f"invalid condition: {condition}")
    adapter.prepare_capture(row)
    candidates = [
        adapter.capture_and_recognize("view1", row),
        adapter.capture_and_recognize("view2", row),
    ]
    extra = required_view_ids(candidates)
    if extra:
        candidates.append(adapter.capture_and_recognize("view3", row))
    expected_ids = ["view1", "view2"] + (["view3"] if extra else [])
    if [item.view_id for item in candidates] != expected_ids:
        raise AssertionError("adapter did not preserve the common current view order")
    if not all(item.method_e_executed for item in candidates):
        raise AssertionError("Method E did not execute for every captured view")

    selected = adapter.select_normal_candidate(candidates, row)
    selected_candidate = next(
        (item for item in candidates if item.view_id == selected.view_id), None
    )
    if selected_candidate is None or not selected_candidate.usable:
        raise RuntimeError("current recognition selection did not return a usable captured view")
    if selected.normal_candidate_id != selected_candidate.normal_candidate_id:
        raise AssertionError("normal candidate identity changed during selection freeze")

    ui = annotate_storage_space if annotator is None else (
        lambda rgb: annotate_storage_space(rgb, annotator=annotator)
    )
    points, gt_mask = ui(selected_candidate.rgb_bgr)
    generated: MaskResult = generate_assigned_mask(
        gt_mask,
        error_type=row["error_type"],
        bin_id=int(row["target_iou_bin"]),
        seed=int(row["random_seed"]),
        max_attempts=max_mask_attempts,
    )
    artifact_paths = (
        {}
        if artifact_dir is None
        else save_mask_artifacts(
            artifact_dir,
            selected_candidate.rgb_bgr,
            points,
            generated,
        )
    )
    method_e = decide_ransac_exclusion(
        condition=condition,
        detected_indices=selected_candidate.method_e_detected_indices,
        detection_executed=selected_candidate.method_e_executed,
        detection_validated_for_exclusion=(
            selected_candidate.method_e_validated_for_exclusion
        ),
    )
    geometry = adapter.recalculate_from_artificial_mask(
        selected,
        selected_candidate,
        generated.artificial_mask,
        method_e,
        row,
    )
    if geometry.metadata.get("view_reselected_after_artificial_error"):
        raise AssertionError("view rescue/reselection after artificial error is prohibited")
    if geometry.metadata.get("candidate_reselected_after_artificial_error"):
        raise AssertionError("candidate rescue/reselection after artificial error is prohibited")
    if geometry.metadata.get("gt_mask_modified_by_method_e"):
        raise AssertionError("Method E must not modify GT")
    if geometry.metadata.get("artificial_mask_modified_by_method_e"):
        raise AssertionError("Method E must not modify the artificial mask")

    motion_result: dict[str, Any] = {}
    if geometry.usable and execute_motion:
        if condition == "without_held_book":
            adapter.prepare_book_for_insertion_after_without_capture(row)
        motion_result = adapter.execute_1011_storage_motion(selected, geometry, row)
    return {
        "trial_id": row["trial_id"],
        "pair_id": row["pair_id"],
        "condition": condition,
        "captured_view_ids": expected_ids,
        "view3_captured": bool(extra),
        "selected_view": selected.view_id,
        "selected_pose_id": selected.pose_id,
        "normal_candidate_id": selected.normal_candidate_id,
        "selected_before_gt": selected.selected_before_gt,
        "selection_basis": "current_storage_recognition_not_gt",
        "selection_frozen_before_artificial_error": True,
        "gt_points_xy_source_pixels": points,
        "mask_artifacts": artifact_paths,
        "source_capture_metadata": selected_candidate.metadata,
        "gt_area_px": int(np.count_nonzero(generated.gt_mask)),
        "artificial_area_px": int(np.count_nonzero(generated.artificial_mask)),
        "actual_iou": generated.actual_iou,
        "target_iou_bin": int(row["target_iou_bin"]),
        "error_type": row["error_type"],
        "random_seed": int(row["random_seed"]),
        "method_e": method_e.as_dict(),
        "geometry_usable": geometry.usable,
        "geometry_metadata": geometry.metadata,
        "motion_executed": bool(geometry.usable and execute_motion),
        "motion_result": motion_result,
    }

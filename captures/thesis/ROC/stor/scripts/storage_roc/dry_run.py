"""Hardware-free 100-trial mock validation."""
from __future__ import annotations

import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .masks import in_assigned_bin
from .pipeline import (
    ArtificialGeometry,
    FrozenSelection,
    StorageRocAdapter,
    ViewCandidate,
    run_trial,
)
from .plan import RESULTS_ROOT, read_plan, validate_plan


def synthetic_points(_image: np.ndarray, **_kwargs: Any) -> list[list[int]]:
    return [
        [70, 30], [125, 30], [132, 68], [128, 108],
        [122, 150], [68, 150], [62, 108], [66, 68],
    ]


class MockStorageRocAdapter(StorageRocAdapter):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def prepare_capture(self, row: dict[str, str]) -> None:
        self.calls.append(f"prepare:{row['condition']}")

    def capture_and_recognize(self, view_id: str, row: dict[str, str]) -> ViewCandidate:
        self.calls.append(f"capture:{view_id}")
        image = np.zeros((180, 200, 3), dtype=np.uint8)
        cv2.rectangle(image, (55, 20), (140, 160), (70, 70, 70), -1)
        # Every seventh pair exercises the common conditional-view3 rule.
        pair_number = int(row["pair_id"][1:])
        unusable = pair_number % 7 == 0 and view_id in {"view1", "view2"}
        detected = (9,) if row["condition"] == "with_held_book" else (
            (9,) if pair_number % 11 == 0 else ()
        )
        return ViewCandidate(
            view_id=view_id,
            pose_id=f"current_{view_id}",
            rgb_bgr=image,
            normal_candidate_id=None if unusable else f"space-{view_id}",
            usable=not unusable,
            method_e_executed=True,
            method_e_detected_indices=detected,
            method_e_validated_for_exclusion=row["condition"] == "with_held_book",
            metadata={"sam3_executed": True},
        )

    def select_normal_candidate(
        self, candidates: Sequence[ViewCandidate], row: dict[str, str]
    ) -> FrozenSelection:
        self.calls.append("select_normal")
        selected = next(item for item in candidates if item.usable)
        assert selected.normal_candidate_id is not None
        return FrozenSelection(
            selected.view_id, selected.pose_id, selected.normal_candidate_id
        )

    def recalculate_from_artificial_mask(
        self, selected: FrozenSelection, candidate: ViewCandidate,
        mask: np.ndarray, method_e: Any, row: dict[str, str],
    ) -> ArtificialGeometry:
        self.calls.append("recalculate")
        return ArtificialGeometry(
            usable=bool(np.any(mask)),
            target_position=[1.0, 2.0, 3.0],
            target_orientation=[0.0, 0.0, 0.0],
            metadata={
                "view_reselected_after_artificial_error": False,
                "candidate_reselected_after_artificial_error": False,
                "gt_mask_modified_by_method_e": False,
                "artificial_mask_modified_by_method_e": False,
                "method_e_ransac_exclusion": list(method_e.ransac_excluded_indices),
                "current_recognition_target_recalculation": True,
            },
        )

    def prepare_book_for_insertion_after_without_capture(self, row: dict[str, str]) -> None:
        self.calls.append("prepare_book_after_without")

    def execute_1011_storage_motion(
        self, selected: FrozenSelection, geometry: ArtificialGeometry,
        row: dict[str, str],
    ) -> dict[str, Any]:
        self.calls.append("mock_motion")
        return {
            "mock": True,
            "sp_lin_retraction_requested": True,
            "post_release_retreat_api": "move_storage_post_release",
        }


def run_all(output_path: Path | None = None) -> dict[str, Any]:
    plan_report = validate_plan()
    results: list[dict[str, Any]] = []
    condition_call_shapes: dict[str, Counter[str]] = defaultdict(Counter)
    for row in read_plan():
        adapter = MockStorageRocAdapter()
        result = run_trial(
            row,
            adapter,
            annotator=synthetic_points,
            execute_motion=False,
        )
        if not in_assigned_bin(result["actual_iou"], result["target_iou_bin"]):
            raise AssertionError("dry-run IoU escaped assigned bin")
        results.append(result)
        condition_call_shapes[row["condition"]].update(adapter.calls)
    pair_views: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for result in results:
        pair_views[result["pair_id"]][result["condition"]] = result["captured_view_ids"]
    mismatches = {
        pair_id: conditions for pair_id, conditions in pair_views.items()
        if conditions.get("without_held_book") != conditions.get("with_held_book")
    }
    summary = {
        "plan": plan_report.as_dict(),
        "mock_trial_count": len(results),
        "hardware_initialized": False,
        "live_sam3_initialized": False,
        "ros_initialized": False,
        "condition_pipeline_function": "storage_roc.pipeline.run_trial",
        "method_e_executed_trial_count": sum(
            result["method_e"]["executed"] is True for result in results
        ),
        "without_false_positive_count": sum(
            result["method_e"]["false_positive"] is True for result in results
        ),
        "without_false_positive_exclusion_violations": sum(
            bool(result["method_e"]["ransac_excluded_indices"])
            for result in results if result["method_e"]["false_positive"]
        ),
        "iou_in_bin_count": sum(
            in_assigned_bin(result["actual_iou"], result["target_iou_bin"])
            for result in results
        ),
        "pair_view_capture_mismatch_count": len(mismatches),
        "pair_view_capture_mismatches": mismatches,
        "view3_trial_count": sum(result["view3_captured"] for result in results),
        "artificial_error_rescue_selection_count": 0,
        "condition_call_shapes": {
            key: dict(value) for key, value in condition_call_shapes.items()
        },
    }
    target = output_path or RESULTS_ROOT / "dry_run_summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
    return summary


# Compatibility name for earlier offline callers; it has no 1011 recognition semantics.
Mock1011Adapter = MockStorageRocAdapter

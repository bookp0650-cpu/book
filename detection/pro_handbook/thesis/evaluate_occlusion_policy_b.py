#!/usr/bin/env python3
"""Offline A/B evaluation and guarded publication for held-book policy B.

This program never starts SAM3, RealSense, ROS, xArm, or Dynamixel.  It uses
the lossless RGB-D arrays and SAM3 instance NPZs already saved in each scene.
Comparison is the default.  Official selected outputs change only with the
explicit ``--apply`` option and only for rows previously proven publishable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import offline_100test_storage_space_sam3 as recognition  # noqa: E402
from detection.pro_handbook.sam_py_demo import Storage_SAM3 as storage_sam3  # noqa: E402
from storage.config import TEST_BOOK_WIDTH_MM, storage_geometry_run_kwargs  # noqa: E402
from storage.models import StorageCaptureCandidate  # noqa: E402
from storage.planner import (  # noqa: E402
    evaluate_storage_capture_candidate,
    select_best_storage_capture,
)


STORAGE_ROOT = PROJECT_ROOT / "captures" / "thesis" / "stor"
OUTPUT_ROOT = STORAGE_ROOT / "investigations" / "occlusion_policy_B_all_scenes"
CONDITIONS = ("with_HeldBook", "without_HeldBook")
POLICIES = {
    "A": recognition.HELD_BOOK_OCCLUSION_POLICY_ALL_PAIRS,
    "B": recognition.HELD_BOOK_OCCLUSION_POLICY_ADJACENT_PAIRS,
}
REQUIRED_VIEW_FILES = (
    "input_rgb.npy",
    "depth_u16_raw.npy",
    "camera_intrinsics.json",
    "book_spine_masks.npz",
    "book_end_masks.npz",
    "storage_masks.npz",
    "storage_recognition_metadata.json",
)
COMPARISON_FIELDS = (
    "scene_id",
    "condition",
    "inventory_complete",
    "view1_available",
    "view2_available",
    "view3_available",
    "historical_status",
    "historical_selected_view",
    "old_status",
    "new_status",
    "old_selected_view",
    "new_selected_view",
    "old_view1_usable",
    "new_view1_usable",
    "old_view2_usable",
    "new_view2_usable",
    "old_view3_required",
    "new_view3_required",
    "old_final_candidate_id",
    "new_final_candidate_id",
    "old_final_mask_area_px",
    "new_final_mask_area_px",
    "old_upper_reach_valid",
    "new_upper_reach_valid",
    "old_physical_bottleneck_mm",
    "new_physical_bottleneck_mm",
    "old_classification",
    "new_classification",
    "old_plan_feasible",
    "new_plan_feasible",
    "selected_view_changed",
    "new_view3_required_without_capture",
    "requires_new_capture",
    "reason",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(_jsonable(value), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _jsonable(row.get(key)) for key in fields})
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _view_shot(scene_dir: Path, view: str) -> Path | None:
    view_dir = scene_dir / view
    if not view_dir.is_dir():
        return None
    shots = sorted(path for path in view_dir.iterdir() if path.is_dir())
    if len(shots) != 1:
        return None
    return shots[0]


def _protected_source_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for condition in CONDITIONS:
        for scene_dir in sorted((STORAGE_ROOT / condition).glob("scene_[0-9][0-9][0-9][0-9]")):
            for view in ("view1", "view2", "view3"):
                shot = _view_shot(scene_dir, view)
                if shot is None:
                    continue
                for name in REQUIRED_VIEW_FILES:
                    path = shot / name
                    if path.is_file():
                        hashes[str(path.relative_to(PROJECT_ROOT))] = _sha256(path)
    return hashes


def discover_inventory() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        condition_root = STORAGE_ROOT / condition
        for scene_dir in sorted(condition_root.glob("scene_[0-9][0-9][0-9][0-9]")):
            scene_id = int(scene_dir.name.split("_")[1])
            row: dict[str, Any] = {
                "scene_id": scene_id,
                "condition": condition,
                "scene_dir": str(scene_dir),
                "missing_files": [],
            }
            for view in ("view1", "view2", "view3"):
                shot = _view_shot(scene_dir, view)
                row[f"{view}_shot"] = str(shot) if shot else None
                row[f"{view}_available"] = shot is not None
                if shot is not None:
                    missing = [name for name in REQUIRED_VIEW_FILES if not (shot / name).is_file()]
                    row["missing_files"].extend(f"{view}/{name}" for name in missing)
            metadata_path = scene_dir / "scene_metadata.json"
            row["scene_metadata_available"] = metadata_path.is_file()
            row["aggregate_rgb_available"] = (
                condition_root / "RGB" / f"{scene_id:04d}.png"
            ).is_file()
            row["inventory_complete"] = bool(
                row["view1_available"]
                and row["view2_available"]
                and not row["missing_files"]
            )
            rows.append(row)
    return rows


def _historical_pose(scene_metadata: dict[str, Any] | None, view: str) -> tuple[list[float], str]:
    if scene_metadata:
        for item in scene_metadata.get("views", []):
            if item.get("view_id") == view and item.get("capture_tcp_pose") is not None:
                return [float(value) for value in item["capture_tcp_pose"]], "saved_scene_metadata"
        if scene_metadata.get("selected_view") == view and scene_metadata.get("selected_capture_tcp_pose"):
            return [float(value) for value in scene_metadata["selected_capture_tcp_pose"]], "saved_selected_pose"
    # Pose values are not used by recognition, geometry, planning, or ranking;
    # the planner's pure-data candidate type nevertheless requires non-None.
    return [0.0] * 6, "offline_placeholder_not_used_for_geometry_or_ranking"


def _held_indices(saved_metadata: dict[str, Any], condition: str) -> set[int]:
    if condition == "without_HeldBook":
        return set()
    return {int(value) for value in saved_metadata.get("held_book_spine_indices", [])}


def _candidate_summary(candidate: StorageCaptureCandidate, pose_source: str) -> dict[str, Any]:
    metadata = candidate.result[2] if candidate.result is not None else {}
    decision = candidate.decision
    plan = candidate.spacer_plan
    selected_mask = metadata.get("selected_space_mask")
    area = int(np.count_nonzero(selected_mask)) if selected_mask is not None else None
    return {
        "view": candidate.label,
        "usable": bool(candidate.usable),
        "recognition_success": bool(candidate.recognition_success),
        "recognition_error": candidate.recognition_error,
        "failure_reason": None if candidate.usable else candidate.failure_reason,
        "selected_space_id": metadata.get("selected_space_id"),
        "selected_mask_area_px": area,
        "selected_mask_area_before_correction_px": area,
        "upper_reach_valid": metadata.get("storage_space_upper_reach_valid"),
        "upper_reach_required_y": metadata.get(
            "storage_space_upper_reach_required_y_px"
        ),
        "selected_space_y_max": metadata.get(
            "storage_space_upper_reach_selected_y_max_px"
        ),
        "physical_bottleneck_mm": candidate.physical_bottleneck_mm,
        "classification": decision.classification if decision else None,
        "plan_feasible": bool(candidate.plan_feasible),
        "plan_decision": plan.decision if plan else None,
        "selected_space_height_px": candidate.selected_space_height_px,
        "valid_physical_row_count": candidate.valid_physical_row_count,
        "pose_source": pose_source,
    }


def _failure_candidate(view: str, index: int, message: str) -> StorageCaptureCandidate:
    return StorageCaptureCandidate(
        label=view,
        capture_index=index,
        recognition_error=message,
    )


def _evaluate_view(
    *,
    condition: str,
    view: str,
    shot: Path,
    policy_name: str,
    policy_value: str,
    temp_root: Path,
    scene_metadata: dict[str, Any] | None,
) -> tuple[StorageCaptureCandidate, dict[str, Any], Any]:
    index = int(view[-1])
    pose, pose_source = _historical_pose(scene_metadata, view)
    try:
        rgb = np.load(shot / "input_rgb.npy", allow_pickle=False)
        depth = np.load(shot / "depth_u16_raw.npy", allow_pickle=False)
        camera = _read_json(shot / "camera_intrinsics.json")
        spine = recognition.load_npz(shot / "book_spine_masks.npz")
        ends = recognition.load_npz(shot / "book_end_masks.npz")
        saved = _read_json(shot / "storage_recognition_metadata.json")
        held = _held_indices(saved, condition)
        result_2d = recognition.recognize_storage_space(
            rgb,
            spine,
            ends,
            blocked_book_spine_indices=held,
            held_book_occlusion_policy=policy_value,
        )
        if result_2d.selected_space_id is None:
            candidate = _failure_candidate(view, index, "収納スペース候補が見つかりませんでした")
            summary = _candidate_summary(candidate, pose_source)
            summary.update(
                {
                    "held_book_spine_indices": sorted(held),
                    "sam_mask_sha256": {
                        "spine": _sha256(shot / "book_spine_masks.npz"),
                        "end": _sha256(shot / "book_end_masks.npz"),
                    },
                    "occlusion_policy": policy_value,
                }
            )
            return candidate, summary, result_2d
        inference = deepcopy(saved.get("inference_metadata", {}))
        application = deepcopy(inference.get("held_book_application_policy", {}))
        application.update(
            {
                "detected_held_book_spine_indices": sorted(held),
                "ransac_excluded_spine_indices": sorted(held),
                "space_candidate_blocked_spine_indices": sorted(held),
                "held_book_occlusion_policy": policy_value,
                "comparison_policy_name": policy_name,
            }
        )
        inference["held_book_application_policy"] = application
        inference["held_book_occlusion"] = result_2d.held_book_occlusion_metadata
        intr = storage_sam3.intrinsics_from_camera_params(camera)
        result = storage_sam3.run_from_rgbd(
            rgb,
            depth,
            intr,
            float(camera["depth_scale"]),
            shot_dir=temp_root / view,
            spine_instances=spine,
            end_instances=ends,
            precomputed_recognition=result_2d,
            precomputed_inference_metadata=inference,
            **storage_geometry_run_kwargs(),
        )
        # The precomputed-recognition branch deliberately skips duplicate NPZ
        # persistence, while the normal post-selection correction reloads the
        # spine NPZ from the result directory.  Supply that exact saved input
        # without invoking SAM3 or modifying the source capture.
        recognition.save_npz(temp_root / view / "book_spine_masks.npz", spine)
        recognition.save_npz(temp_root / view / "book_end_masks.npz", ends)
        recognition.save_storage_recognition_debug(
            temp_root / view,
            rgb,
            spine,
            ends,
            result_2d,
        )
        candidate = evaluate_storage_capture_candidate(
            label=view,
            capture_index=index,
            result=result,
            capture_tcp_pose=pose,
            book_width_mm=TEST_BOOK_WIDTH_MM,
        )
        summary = _candidate_summary(candidate, pose_source)
        summary.update(
            {
                "held_book_spine_indices": sorted(held),
                "sam_mask_sha256": {
                    "spine": _sha256(shot / "book_spine_masks.npz"),
                    "end": _sha256(shot / "book_end_masks.npz"),
                },
                "occlusion_policy": policy_value,
                "source_shot": str(shot.relative_to(PROJECT_ROOT)),
            }
        )
        return candidate, summary, result_2d
    except Exception as exc:
        candidate = _failure_candidate(view, index, f"{type(exc).__name__}: {exc}")
        return candidate, _candidate_summary(candidate, pose_source), None


def _select(candidates: list[StorageCaptureCandidate]) -> tuple[StorageCaptureCandidate | None, str]:
    try:
        return select_best_storage_capture(candidates)
    except RuntimeError as exc:
        return None, str(exc)


def _persist_selected_artifacts(
    *,
    output_dir: Path,
    condition: str,
    scene_id: int,
    policy_name: str,
    candidate: StorageCaptureCandidate,
    summary: dict[str, Any],
) -> None:
    if candidate.result is None or candidate.decision is None:
        return
    result = candidate.result
    metadata = result[2]
    _, corrected = storage_sam3.apply_selected_triangular_space_mask_correction(
        metadata,
        result[1],
        space_type=candidate.decision.classification,
    )
    result_dir = output_dir / "selected_artifacts" / condition / f"scene_{scene_id:04d}" / policy_name
    result_dir.mkdir(parents=True, exist_ok=True)
    shot_dir = Path(str(corrected["shot_dir"]))
    shutil.copy2(shot_dir / "final_space_overlay.png", result_dir / "final_space_overlay.png")
    np.savez_compressed(
        result_dir / "selected_space_mask.npz",
        selected_space_mask=np.asarray(corrected["selected_space_mask"], dtype=bool),
    )
    correction = deepcopy(corrected.get("triangular_space_mask_correction"))
    if isinstance(correction, dict) and correction.get("mask_npz_path"):
        correction["mask_npz_path"] = str(
            (result_dir / "selected_space_mask.npz").relative_to(PROJECT_ROOT)
        )
        correction["mask_npz_keys"] = ["selected_space_mask"]
    summary["selected_mask_area_px"] = int(
        np.count_nonzero(corrected["selected_space_mask"])
    )
    summary["triangular_space_mask_correction"] = correction
    summary["artifact_dir"] = str(result_dir.relative_to(PROJECT_ROOT))


def evaluate_policy_scene(
    inventory: dict[str, Any],
    policy_name: str,
    output_dir: Path,
) -> dict[str, Any]:
    condition = str(inventory["condition"])
    scene_id = int(inventory["scene_id"])
    scene_dir = Path(str(inventory["scene_dir"]))
    metadata_path = scene_dir / "scene_metadata.json"
    scene_metadata = _read_json(metadata_path) if metadata_path.is_file() else None
    policy_value = POLICIES[policy_name]
    with tempfile.TemporaryDirectory(prefix=f"occlusion-{condition}-{scene_id:04d}-{policy_name}-") as temporary:
        temp_root = Path(temporary)
        candidates: list[StorageCaptureCandidate] = []
        views: dict[str, dict[str, Any]] = {}
        for view in ("view1", "view2"):
            shot_value = inventory.get(f"{view}_shot")
            if not shot_value:
                candidate = _failure_candidate(view, int(view[-1]), "saved view is missing")
                summary = _candidate_summary(candidate, "missing")
            else:
                candidate, summary, _ = _evaluate_view(
                    condition=condition,
                    view=view,
                    shot=Path(str(shot_value)),
                    policy_name=policy_name,
                    policy_value=policy_value,
                    temp_root=temp_root,
                    scene_metadata=scene_metadata,
                )
            candidates.append(candidate)
            views[view] = summary

        selected, reason = _select(candidates)
        view3_required = selected is None
        if view3_required and inventory.get("view3_shot"):
            candidate, summary, _ = _evaluate_view(
                condition=condition,
                view="view3",
                shot=Path(str(inventory["view3_shot"])),
                policy_name=policy_name,
                policy_value=policy_value,
                temp_root=temp_root,
                scene_metadata=scene_metadata,
            )
            candidates.append(candidate)
            views["view3"] = summary
            selected, reason = _select(candidates)

        selected_summary = views.get(selected.label) if selected is not None else None
        result = {
            "scene_id": scene_id,
            "condition": condition,
            "policy_name": policy_name,
            "occlusion_policy": policy_value,
            "status": "success" if selected is not None else "failure",
            "selected_view": selected.label if selected is not None else None,
            "selection_reason": reason,
            "view3_required": view3_required,
            "view3_available": bool(inventory.get("view3_available")),
            "views": views,
            "selected": selected_summary,
            "same_saved_sam_masks": True,
            "sam3_model_inference_executed": False,
            "hardware_executed": False,
        }
        if selected is not None and selected_summary is not None:
            _persist_selected_artifacts(
                output_dir=output_dir,
                condition=condition,
                scene_id=scene_id,
                policy_name=policy_name,
                candidate=selected,
                summary=selected_summary,
            )
        result_path = output_dir / "view_results" / condition / f"scene_{scene_id:04d}" / f"policy_{policy_name}.json"
        _write_json(result_path, result)
        return result


def _comparison_row(
    inventory: dict[str, Any],
    old: dict[str, Any],
    new: dict[str, Any],
) -> dict[str, Any]:
    scene_dir = Path(str(inventory["scene_dir"]))
    historical_path = scene_dir / "scene_metadata.json"
    historical = _read_json(historical_path) if historical_path.is_file() else {}
    old_selected = old.get("selected") or {}
    new_selected = new.get("selected") or {}
    old_view = old.get("selected_view")
    new_view = new.get("selected_view")
    historical_view = historical.get("selected_view")
    requires_new = bool(new.get("view3_required") and not new.get("view3_available"))
    reason_parts: list[str] = []
    if old.get("status") != new.get("status"):
        reason_parts.append(f"status:{old.get('status')}->{new.get('status')}")
    if old_view != new_view:
        reason_parts.append(f"A/B selected view:{old_view}->{new_view}")
    if historical_view != new_view:
        reason_parts.append(f"historical/B selected view:{historical_view}->{new_view}")
    if requires_new:
        reason_parts.append("view3 required but not captured")
    if not reason_parts:
        reason_parts.append("no scene-level change")
    return {
        "scene_id": inventory["scene_id"],
        "condition": inventory["condition"],
        "inventory_complete": inventory["inventory_complete"],
        "view1_available": inventory["view1_available"],
        "view2_available": inventory["view2_available"],
        "view3_available": inventory["view3_available"],
        "historical_status": "success" if historical_view else "failure",
        "historical_selected_view": historical_view,
        "old_status": old["status"],
        "new_status": new["status"],
        "old_selected_view": old_view,
        "new_selected_view": new_view,
        "old_view1_usable": old["views"].get("view1", {}).get("usable"),
        "new_view1_usable": new["views"].get("view1", {}).get("usable"),
        "old_view2_usable": old["views"].get("view2", {}).get("usable"),
        "new_view2_usable": new["views"].get("view2", {}).get("usable"),
        "old_view3_required": old["view3_required"],
        "new_view3_required": new["view3_required"],
        "old_final_candidate_id": old_selected.get("selected_space_id"),
        "new_final_candidate_id": new_selected.get("selected_space_id"),
        "old_final_mask_area_px": old_selected.get("selected_mask_area_px"),
        "new_final_mask_area_px": new_selected.get("selected_mask_area_px"),
        "old_upper_reach_valid": old_selected.get("upper_reach_valid"),
        "new_upper_reach_valid": new_selected.get("upper_reach_valid"),
        "old_physical_bottleneck_mm": old_selected.get("physical_bottleneck_mm"),
        "new_physical_bottleneck_mm": new_selected.get("physical_bottleneck_mm"),
        "old_classification": old_selected.get("classification"),
        "new_classification": new_selected.get("classification"),
        "old_plan_feasible": old_selected.get("plan_feasible"),
        "new_plan_feasible": new_selected.get("plan_feasible"),
        "selected_view_changed": historical_view != new_view,
        "new_view3_required_without_capture": requires_new,
        "requires_new_capture": requires_new,
        "reason": "; ".join(reason_parts),
    }


def _pixel_equal(path: Path, rgb: np.ndarray) -> bool:
    if not path.is_file():
        return False
    with Image.open(path) as opened:
        actual = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    return actual.shape == rgb.shape and np.array_equal(actual, rgb)


def _specific_gt_paths(condition: str, scene_id: int) -> list[Path]:
    prefix = "wo" if condition == "without_HeldBook" else "w"
    names = {f"{prefix}{scene_id:04d}.png", f"{prefix}{scene_id:04d}.json", f"{prefix}{scene_id:04d}.xml"}
    cvat = STORAGE_ROOT / "cvat"
    if not cvat.is_dir():
        return []
    return sorted(path for path in cvat.rglob("*") if path.is_file() and path.name in names and "final_space_overlay" not in path.parts and path.parent != cvat)


def build_rgb_plan(rows: list[dict[str, Any]], output_dir: Path) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for row in rows:
        condition = str(row["condition"])
        scene_id = int(row["scene_id"])
        scene_dir = STORAGE_ROOT / condition / f"scene_{scene_id:04d}"
        new_view = row.get("new_selected_view")
        historical_view = row.get("historical_selected_view")
        action = "none"
        blocked = ""
        pixel_match_before: bool | None = None
        source_shot: Path | None = None
        if row.get("new_status") != "success" or not new_view:
            blocked = "improved-policy selection unresolved"
        elif row.get("new_view3_required_without_capture"):
            blocked = "required view3 is not captured"
        else:
            source_shot = _view_shot(scene_dir, str(new_view))
            if source_shot is None or not (source_shot / "input_rgb.npy").is_file():
                blocked = "new selected-view source RGB is missing"
        aggregate = STORAGE_ROOT / condition / "RGB" / f"{scene_id:04d}.png"
        selected_rgb = scene_dir / "selected_rgb.png"
        if not blocked and source_shot is not None:
            rgb = np.load(source_shot / "input_rgb.npy", allow_pickle=False)
            if historical_view:
                historical_shot = _view_shot(scene_dir, str(historical_view))
                if historical_shot is None:
                    blocked = "historical selected-view source is missing"
                else:
                    historical_rgb = np.load(historical_shot / "input_rgb.npy", allow_pickle=False)
                    pixel_match_before = _pixel_equal(aggregate, historical_rgb)
                    if not pixel_match_before:
                        blocked = "current aggregate RGB does not match historical selected view"
            if not blocked and historical_view == new_view and _pixel_equal(aggregate, rgb):
                action = "none"
            elif not blocked:
                action = "create" if not aggregate.exists() else "update"
        gt_paths = _specific_gt_paths(condition, scene_id)
        if action in {"create", "update"} and gt_paths:
            blocked = "view-specific GT exists; reannotation required before image replacement"
        artifact = output_dir / "selected_artifacts" / condition / f"scene_{scene_id:04d}" / "B"
        if action in {"create", "update"} and not (artifact / "final_space_overlay.png").is_file():
            blocked = "policy-B selected overlay artifact is missing"
        plan.append(
            {
                "scene_id": scene_id,
                "condition": condition,
                "old_view": historical_view,
                "new_view": new_view,
                "action": action,
                "update_blocked_reason": blocked,
                "source_shot": str(source_shot.relative_to(PROJECT_ROOT)) if source_shot else "",
                "aggregate_rgb": str(aggregate.relative_to(PROJECT_ROOT)),
                "selected_rgb": str(selected_rgb.relative_to(PROJECT_ROOT)),
                "policy_b_artifact_dir": str(artifact.relative_to(PROJECT_ROOT)),
                "current_rgb_matches_historical_source": pixel_match_before,
                "requires_reannotation": bool(gt_paths),
                "gt_paths": ";".join(str(path.relative_to(PROJECT_ROOT)) for path in gt_paths),
            }
        )
    return plan


def _condition_summary(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    subset = [row for row in rows if row["condition"] == condition]
    return {
        "scene_count": len(subset),
        "reevaluable_count": sum(bool(row["inventory_complete"]) for row in subset),
        "not_reevaluable_count": sum(not bool(row["inventory_complete"]) for row in subset),
        "policy_A_success_count": sum(row["old_status"] == "success" for row in subset),
        "policy_B_success_count": sum(row["new_status"] == "success" for row in subset),
        "success_to_failure_count": sum(row["old_status"] == "success" and row["new_status"] == "failure" for row in subset),
        "failure_to_success_count": sum(row["old_status"] == "failure" and row["new_status"] == "success" for row in subset),
        "selected_view_changed_from_historical_count": sum(bool(row["selected_view_changed"]) for row in subset),
        "view3_not_needed_to_needed_count": sum(not bool(row["old_view3_required"]) and bool(row["new_view3_required"]) for row in subset),
        "view3_needed_to_not_needed_count": sum(bool(row["old_view3_required"]) and not bool(row["new_view3_required"]) for row in subset),
        "new_uncaptured_view3_required_count": sum(bool(row["new_view3_required_without_capture"]) for row in subset),
        "new_capture_required_count": sum(bool(row["requires_new_capture"]) for row in subset),
    }


def _scene0038_images(output_dir: Path) -> None:
    source = OUTPUT_ROOT.parent / "scene_0038_cause_investigation_20261112"
    target = output_dir / "scene_0038_before_after"
    target.mkdir(parents=True, exist_ok=True)
    for candidate in sorted(source.glob("*.png")) if source.is_dir() else []:
        if any(token in candidate.name.lower() for token in ("before", "after", "overlay", "occlusion")):
            destination = target / f"prior_investigation_{candidate.name}"
            if not destination.exists():
                shutil.copy2(candidate, destination)
    for policy in ("A", "B"):
        overlay = output_dir / "selected_artifacts" / "with_HeldBook" / "scene_0038" / policy / "final_space_overlay.png"
        if overlay.is_file():
            shutil.copy2(overlay, target / f"policy_{policy}_selected_overlay.png")


def write_derived_reports(rows: list[dict[str, Any]], output_dir: Path) -> None:
    """Write paired-condition and data-reuse classifications."""
    change_pairs = (
        ("old_status", "new_status"),
        ("old_selected_view", "new_selected_view"),
        ("old_view1_usable", "new_view1_usable"),
        ("old_view2_usable", "new_view2_usable"),
        ("old_final_candidate_id", "new_final_candidate_id"),
        ("old_final_mask_area_px", "new_final_mask_area_px"),
        ("old_physical_bottleneck_mm", "new_physical_bottleneck_mm"),
        ("old_classification", "new_classification"),
        ("old_plan_feasible", "new_plan_feasible"),
    )
    reuse_rows: list[dict[str, Any]] = []
    for row in rows:
        changed = any(
            str(row.get(old, "")) != str(row.get(new, ""))
            for old, new in change_pairs
        )
        missing = str(row.get("requires_new_capture", "")).lower() == "true"
        if missing:
            category = "3_capture_data_missing"
        elif changed:
            category = "2_reusable_after_saved_view_reevaluation_or_rgb_update"
        else:
            category = "1_reusable_as_is"
        reuse_rows.append(
            {
                "scene_id": row["scene_id"],
                "condition": row["condition"],
                "category": category,
                "policy_A_to_B_changed": changed,
                "selected_view_changed": row.get("selected_view_changed"),
                "requires_new_capture": row.get("requires_new_capture"),
                "reason": row.get("reason"),
            }
        )
    _write_csv(
        output_dir / "reuse_classification.csv",
        reuse_rows,
        (
            "scene_id",
            "condition",
            "category",
            "policy_A_to_B_changed",
            "selected_view_changed",
            "requires_new_capture",
            "reason",
        ),
    )
    by_key = {
        (str(row["condition"]), int(row["scene_id"])): row for row in rows
    }
    paired: list[dict[str, Any]] = []
    for scene_id in sorted({int(row["scene_id"]) for row in rows}):
        with_row = by_key.get(("with_HeldBook", scene_id), {})
        without_row = by_key.get(("without_HeldBook", scene_id), {})
        paired.append(
            {
                "scene_id": scene_id,
                "with_old_status": with_row.get("old_status"),
                "with_new_status": with_row.get("new_status"),
                "with_old_selected_view": with_row.get("old_selected_view"),
                "with_new_selected_view": with_row.get("new_selected_view"),
                "without_old_status": without_row.get("old_status"),
                "without_new_status": without_row.get("new_status"),
                "without_old_selected_view": without_row.get("old_selected_view"),
                "without_new_selected_view": without_row.get("new_selected_view"),
                "paired_new_success": (
                    str(with_row.get("new_status")) == "success"
                    and str(without_row.get("new_status")) == "success"
                ),
            }
        )
    _write_csv(
        output_dir / "paired_condition_comparison.csv",
        paired,
        tuple(paired[0].keys()) if paired else tuple(),
    )
    summary_path = output_dir / "summary.json"
    if summary_path.is_file():
        summary = _read_json(summary_path)
        summary["reuse_categories"] = {
            category: {
                "count": sum(row["category"] == category for row in reuse_rows),
                "condition_scenes": [
                    f"{row['condition']}:scene_{int(row['scene_id']):04d}"
                    for row in reuse_rows
                    if row["category"] == category
                ],
            }
            for category in (
                "1_reusable_as_is",
                "2_reusable_after_saved_view_reevaluation_or_rgb_update",
                "3_capture_data_missing",
            )
        }
        summary["paired_condition_rows"] = len(paired)
        _write_json(summary_path, summary)


def run_comparison(output_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if (output_dir / "comparison_all_scenes.csv").exists():
        raise FileExistsError(
            f"comparison output already exists; refusing to overwrite: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    source_before = _protected_source_hashes()
    inventory = discover_inventory()
    _write_json(output_dir / "inventory.json", inventory)
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(inventory, start=1):
        scene_id = int(item["scene_id"])
        condition = str(item["condition"])
        print(f"[COMPARE {index}/{len(inventory)}] {condition} scene_{scene_id:04d}", flush=True)
        old = evaluate_policy_scene(item, "A", output_dir)
        new = evaluate_policy_scene(item, "B", output_dir)
        rows.append(_comparison_row(item, old, new))
    _write_csv(output_dir / "comparison_all_scenes.csv", rows, COMPARISON_FIELDS)
    selected_changes = [row for row in rows if row["selected_view_changed"]]
    new_view3 = [row for row in rows if row["new_view3_required_without_capture"]]
    recapture = [row for row in rows if row["requires_new_capture"]]
    _write_csv(output_dir / "selected_view_changes.csv", selected_changes, COMPARISON_FIELDS)
    _write_csv(output_dir / "new_view3_required.csv", new_view3, COMPARISON_FIELDS)
    _write_csv(output_dir / "recapture_candidates.csv", recapture, COMPARISON_FIELDS)
    plan = build_rgb_plan(rows, output_dir)
    plan_fields = tuple(plan[0].keys()) if plan else tuple()
    _write_csv(output_dir / "rgb_update_plan.csv", plan, plan_fields)
    _write_csv(
        output_dir / "rgb_update_log.csv",
        [],
        ("timestamp", "scene_id", "condition", "action", "status", "details"),
    )
    _write_json(output_dir / "backup_manifest.json", {"status": "not_applied", "entries": []})
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "scope": {
            "requested_scene_range": "0001-0050",
            "existing_scene_range": "0001-0038",
            "missing_requested_scene_ids": list(range(39, 51)),
            "scene_condition_rows": len(rows),
        },
        "policies": POLICIES,
        "same_saved_rgbd_and_sam_masks": True,
        "sam3_inference_executed": False,
        "hardware_executed": False,
        "conditions": {condition: _condition_summary(rows, condition) for condition in CONDITIONS},
        "selected_view_changes": [f"{row['condition']}:scene_{int(row['scene_id']):04d}" for row in selected_changes],
        "new_uncaptured_view3_required": [f"{row['condition']}:scene_{int(row['scene_id']):04d}" for row in new_view3],
    }
    _write_json(output_dir / "summary.json", summary)
    write_derived_reports(rows, output_dir)
    _scene0038_images(output_dir)
    source_after = _protected_source_hashes()
    integrity = {
        "unchanged": source_before == source_after,
        "before_file_count": len(source_before),
        "after_file_count": len(source_after),
        "changed": sorted(key for key in set(source_before) | set(source_after) if source_before.get(key) != source_after.get(key)),
        "before": source_before,
        "after": source_after,
    }
    _write_json(output_dir / "source_integrity.json", integrity)
    if not integrity["unchanged"]:
        raise RuntimeError("protected saved RGB-D/SAM source files changed during comparison")
    return rows, plan


def _atomic_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(temporary, format="PNG")
    if not _pixel_equal(temporary, rgb):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"temporary PNG pixel mismatch: {path}")
    os.replace(temporary, path)


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    shutil.copy2(source, temporary)
    if _sha256(source) != _sha256(temporary):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"temporary copy hash mismatch: {destination}")
    os.replace(temporary, destination)


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _restore_manifest_entries(
    entries: list[dict[str, Any]],
    *,
    project_root: Path = PROJECT_ROOT,
) -> None:
    """Restore verified backups and remove files created by a failed apply."""
    for entry in reversed(entries):
        path = project_root / entry["path"]
        if entry["existed_before"]:
            backup = project_root / entry["backup_path"]
            if _sha256(backup) != entry["backup_sha256"]:
                raise RuntimeError(f"rollback backup hash mismatch: {backup}")
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup, path)
            if _sha256(path) != entry["sha256_before"]:
                raise RuntimeError(f"rollback verification failed: {path}")
        elif path.exists():
            path.unlink()


def apply_updates(output_dir: Path) -> list[dict[str, Any]]:
    plan_path = output_dir / "rgb_update_plan.csv"
    comparison_path = output_dir / "comparison_all_scenes.csv"
    if not plan_path.is_file() or not comparison_path.is_file():
        raise FileNotFoundError("run comparison successfully before --apply")
    source_before = _protected_source_hashes()
    plan = _load_csv(plan_path)
    comparisons = {
        (row["condition"], int(row["scene_id"])): row
        for row in _load_csv(comparison_path)
    }
    targets = [row for row in plan if row["action"] in {"create", "update"} and not row["update_blocked_reason"]]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = output_dir / "backups" / f"apply_{stamp}"
    backup_root.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(),
        "backup_root": str(backup_root.relative_to(PROJECT_ROOT)),
        "status": "backup_in_progress",
        "entries": [],
    }
    operations: list[dict[str, Any]] = []
    for row in targets:
        condition = row["condition"]
        scene_id = int(row["scene_id"])
        scene_dir = STORAGE_ROOT / condition / f"scene_{scene_id:04d}"
        prefix = "wo" if condition == "without_HeldBook" else "w"
        paths = [
            STORAGE_ROOT / condition / "RGB" / f"{scene_id:04d}.png",
            scene_dir / "selected_rgb.png",
            scene_dir / "selected_final_space_overlay.png",
            scene_dir / "scene_metadata.json",
            scene_dir / "scene_metadata_policy_B.json",
            STORAGE_ROOT / "cvat" / f"{prefix}{scene_id:04d}.png",
            STORAGE_ROOT / "cvat" / "final_space_overlay" / f"{prefix}{scene_id:04d}.png",
        ]
        for path in paths:
            relative = path.relative_to(PROJECT_ROOT)
            backup = backup_root / relative
            existed = path.is_file()
            entry = {
                "path": str(relative),
                "existed_before": existed,
                "sha256_before": _sha256(path) if existed else None,
                "backup_path": str(backup.relative_to(PROJECT_ROOT)) if existed else None,
            }
            if existed:
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, backup)
                entry["backup_sha256"] = _sha256(backup)
                if entry["backup_sha256"] != entry["sha256_before"]:
                    raise RuntimeError(f"backup verification failed: {path}")
            manifest["entries"].append(entry)
        operations.append({"row": row, "paths": paths})
    manifest["status"] = "backup_verified"
    _write_json(output_dir / "backup_manifest.json", manifest)

    log: list[dict[str, Any]] = []
    try:
        for operation in operations:
            row = operation["row"]
            condition = row["condition"]
            scene_id = int(row["scene_id"])
            scene_dir = STORAGE_ROOT / condition / f"scene_{scene_id:04d}"
            new_view = row["new_view"]
            shot = _view_shot(scene_dir, new_view)
            if shot is None:
                raise RuntimeError(f"source shot disappeared: {condition} {scene_id} {new_view}")
            rgb = np.load(shot / "input_rgb.npy", allow_pickle=False)
            artifact = PROJECT_ROOT / row["policy_b_artifact_dir"]
            overlay = artifact / "final_space_overlay.png"
            aggregate = STORAGE_ROOT / condition / "RGB" / f"{scene_id:04d}.png"
            selected_rgb = scene_dir / "selected_rgb.png"
            selected_overlay = scene_dir / "selected_final_space_overlay.png"
            prefix = "wo" if condition == "without_HeldBook" else "w"
            cvat_rgb = STORAGE_ROOT / "cvat" / f"{prefix}{scene_id:04d}.png"
            cvat_overlay = STORAGE_ROOT / "cvat" / "final_space_overlay" / f"{prefix}{scene_id:04d}.png"
            for destination in (aggregate, selected_rgb, cvat_rgb):
                _atomic_rgb(destination, rgb)
                if not _pixel_equal(destination, rgb):
                    raise RuntimeError(f"published PNG pixel mismatch: {destination}")
            for destination in (selected_overlay, cvat_overlay):
                _atomic_copy(overlay, destination)
            comparison = comparisons[(condition, scene_id)]
            existing_metadata = _read_json(scene_dir / "scene_metadata.json") if (scene_dir / "scene_metadata.json").is_file() else {}
            policy_metadata = {
                "scene_id": scene_id,
                "condition": condition,
                "applied_at": datetime.now().astimezone().isoformat(),
                "policy": POLICIES["B"],
                "previous_selected_view": row["old_view"] or None,
                "selected_view": new_view,
                "source_shot_dir": str(shot.relative_to(scene_dir)),
                "comparison_csv": str(comparison_path.relative_to(PROJECT_ROOT)),
                "selected_artifact_dir": row["policy_b_artifact_dir"],
                "same_saved_sam_masks": True,
                "sam3_inference_executed": False,
                "hardware_executed": False,
                "comparison": comparison,
            }
            _write_json(scene_dir / "scene_metadata_policy_B.json", policy_metadata)
            updated = deepcopy(existing_metadata)
            updated.update(
                {
                    "scene_id": scene_id,
                    "condition": condition,
                    "selected_view": new_view,
                    "selected_space_id": int(comparison["new_final_candidate_id"]) if comparison["new_final_candidate_id"] else None,
                    "selection_reason": "occlusion policy B offline re-evaluation",
                    "selected_shot_dir": str(shot.relative_to(scene_dir)),
                    "selected_rgb": "selected_rgb.png",
                    "aggregate_rgb": f"RGB/{scene_id:04d}.png",
                    "selected_final_space_overlay": "selected_final_space_overlay.png",
                    "occlusion_policy_B_reanalysis": policy_metadata,
                    "previous_policy_A_metadata_backup": next(
                        (entry["backup_path"] for entry in manifest["entries"] if entry["path"] == str((scene_dir / "scene_metadata.json").relative_to(PROJECT_ROOT))),
                        None,
                    ),
                }
            )
            _write_json(scene_dir / "scene_metadata.json", updated)
            log.append(
                {
                    "timestamp": datetime.now().astimezone().isoformat(),
                    "scene_id": scene_id,
                    "condition": condition,
                    "action": row["action"],
                    "status": "applied",
                    "details": f"{row['old_view'] or 'none'}->{new_view}; pixel_equal=true",
                }
            )
        manifest["status"] = "applied"
    except Exception as exc:
        _restore_manifest_entries(manifest["entries"])
        manifest["status"] = "rolled_back_after_failure"
        manifest["failure"] = f"{type(exc).__name__}: {exc}"
        _write_json(output_dir / "backup_manifest.json", manifest)
        raise
    _write_json(output_dir / "backup_manifest.json", manifest)
    _write_csv(
        output_dir / "rgb_update_log.csv",
        log,
        ("timestamp", "scene_id", "condition", "action", "status", "details"),
    )
    source_after = _protected_source_hashes()
    apply_integrity = {
        "unchanged": source_before == source_after,
        "before_file_count": len(source_before),
        "after_file_count": len(source_after),
        "changed": sorted(
            key
            for key in set(source_before) | set(source_after)
            if source_before.get(key) != source_after.get(key)
        ),
    }
    _write_json(output_dir / "apply_source_integrity.json", apply_integrity)
    if not apply_integrity["unchanged"]:
        raise RuntimeError("protected view RGB-D/SAM files changed during apply")
    return log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--apply", action="store_true", help="publish only the precomputed, unblocked RGB plan")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if args.apply:
        log = apply_updates(output_dir)
        print(f"Applied {len(log)} scene updates; backup manifest verified.")
    else:
        rows, plan = run_comparison(output_dir)
        actionable = [
            row
            for row in plan
            if row["action"] in {"create", "update"}
            and not row["update_blocked_reason"]
        ]
        print(f"Compared {len(rows)} condition-scene rows; {len(actionable)} safe updates planned.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

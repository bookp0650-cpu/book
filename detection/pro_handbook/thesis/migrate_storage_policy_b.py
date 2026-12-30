#!/usr/bin/env python3
"""Back up and migrate saved thesis storage recognition artifacts to policy B.

The migration is offline-only.  It reuses saved RGB-D and SAM3 instance NPZs,
stages all results before publication, and rolls every managed destination back
from the verified backup if publication or final validation fails.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy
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
from detection.pro_handbook.thesis import evaluate_occlusion_policy_b as evaluation  # noqa: E402
from storage.config import TEST_BOOK_WIDTH_MM, storage_geometry_run_kwargs  # noqa: E402
from storage.models import StorageCaptureCandidate  # noqa: E402
from storage.planner import evaluate_storage_capture_candidate, select_best_storage_capture  # noqa: E402


STORAGE_ROOT = PROJECT_ROOT / "captures" / "thesis" / "stor"
BACKUP_PARENT = PROJECT_ROOT / "backups"
REPORT_PARENT = STORAGE_ROOT / "investigations"
CONDITIONS = ("with_HeldBook", "without_HeldBook")
VIEWS = ("view1", "view2", "view3")
POLICY_B = recognition.HELD_BOOK_OCCLUSION_POLICY_ADJACENT_PAIRS

PROTECTED_VIEW_FILES = (
    "input_rgb.npy",
    "depth_u16_raw.npy",
    "depth_u16.npy",
    "camera_intrinsics.json",
    "book_spine_masks.npz",
    "book_end_masks.npz",
)
MANAGED_VIEW_FILES = (
    "all_space_candidates_overlay.png",
    "book_end_overlay.png",
    "book_spine_overlay.png",
    "book_spine_ransac_points.npz",
    "final_space_overlay.png",
    "final_space_target_point.png",
    "geometry_metadata.json",
    "held_book_detection.json",
    "held_book_spine_overlay.png",
    "original_prediction_mask.png",
    "storage_masks.npz",
    "storage_recognition_metadata.json",
    "triangular_space_mask_correction.json",
    "triangular_space_masks.npz",
)
SCENE_FILES = (
    "scene_metadata.json",
    "scene_metadata_policy_B.json",
    "selected_rgb.png",
    "selected_final_space_overlay.png",
)
CODE_AND_SETTINGS_FILES = (
    "offline_100test_storage_space_sam3.py",
    "detection/pro_handbook/sam_py_demo/Storage_SAM3.py",
    "detection/pro_handbook/thesis/storage_recognition_collection.py",
    "detection/pro_handbook/thesis/evaluate_occlusion_policy_b.py",
    "detection/pro_handbook/thesis/migrate_storage_policy_b.py",
    "storage/config.py",
    "storage/planner.py",
    "storage/analysis.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = tuple(rows[0].keys()) if rows else (
        "scene_id",
        "condition",
        "status",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(_jsonable(rows))
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    shutil.copy2(source, temporary)
    if _sha256(source) != _sha256(temporary):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"atomic-copy verification failed: {destination}")
    os.replace(temporary, destination)


def _atomic_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(
        temporary,
        format="PNG",
    )
    with Image.open(temporary) as opened:
        actual = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    if actual.shape != rgb.shape or not np.array_equal(actual, rgb):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"temporary RGB is not pixel exact: {path}")
    os.replace(temporary, path)


def _shot_dir(scene_dir: Path, view: str) -> Path | None:
    parent = scene_dir / view
    if not parent.is_dir():
        return None
    shots = sorted(path for path in parent.iterdir() if path.is_dir())
    if len(shots) != 1:
        raise RuntimeError(f"expected exactly one shot directory: {parent} ({len(shots)})")
    return shots[0]


def _scenes() -> list[tuple[str, int, Path]]:
    rows: list[tuple[str, int, Path]] = []
    for condition in CONDITIONS:
        for scene_id in range(1, 39):
            scene = STORAGE_ROOT / condition / f"scene_{scene_id:04d}"
            if not scene.is_dir():
                raise FileNotFoundError(scene)
            rows.append((condition, scene_id, scene))
    return rows


def _target_universe() -> list[Path]:
    targets: set[Path] = set()
    for condition, scene_id, scene in _scenes():
        for view in VIEWS:
            shot = _shot_dir(scene, view)
            if shot is not None:
                targets.update(shot / name for name in MANAGED_VIEW_FILES)
        targets.update(scene / name for name in SCENE_FILES)
        targets.add(STORAGE_ROOT / condition / "RGB" / f"{scene_id:04d}.png")
        prefix = "w" if condition == "with_HeldBook" else "wo"
        targets.add(STORAGE_ROOT / "cvat" / f"{prefix}{scene_id:04d}.png")
        targets.add(
            STORAGE_ROOT
            / "cvat"
            / "final_space_overlay"
            / f"{prefix}{scene_id:04d}.png"
        )
    return sorted(targets)


def _hash_paths(paths: list[Path]) -> dict[str, str]:
    return {
        str(path.relative_to(PROJECT_ROOT)): _sha256(path)
        for path in sorted(set(paths))
        if path.is_file()
    }


def protected_source_hashes() -> dict[str, str]:
    paths: list[Path] = []
    for _, _, scene in _scenes():
        for view in VIEWS:
            shot = _shot_dir(scene, view)
            if shot is not None:
                paths.extend(shot / name for name in PROTECTED_VIEW_FILES)
    return _hash_paths(paths)


def protected_gt_and_roc_hashes() -> dict[str, str]:
    paths: list[Path] = []
    old_cvat = STORAGE_ROOT / "with_HeldBook" / "old" / "cvat"
    if old_cvat.is_dir():
        paths.extend(path for path in old_cvat.rglob("*") if path.is_file())
    archive = STORAGE_ROOT / "storage_1-50.zip"
    if archive.is_file():
        paths.append(archive)
    paths.extend(
        path
        for path in (PROJECT_ROOT / "detection" / "pro_handbook" / "thesis").glob("roc*.py")
        if path.is_file()
    )
    for relative in (
        "captures/thesis/ROC/stor/results/experiment_plan.csv",
        "captures/thesis/ROC/stor/results/trials.csv",
    ):
        path = PROJECT_ROOT / relative
        if path.is_file():
            paths.append(path)
    return _hash_paths(paths)


def code_hashes() -> dict[str, str]:
    return _hash_paths([PROJECT_ROOT / relative for relative in CODE_AND_SETTINGS_FILES])


def create_verified_backup(stamp: str) -> tuple[Path, dict[str, Any]]:
    backup_root = BACKUP_PARENT / f"stor_recognition_before_policy_B_{stamp}"
    backup_root.mkdir(parents=True, exist_ok=False)
    entries: list[dict[str, Any]] = []
    for target in _target_universe():
        relative = target.relative_to(PROJECT_ROOT)
        exists = target.is_file()
        entry: dict[str, Any] = {
            "path": str(relative),
            "existed_before": exists,
            "sha256_before": _sha256(target) if exists else None,
            "backup_path": None,
            "backup_sha256": None,
        }
        if exists:
            backup = backup_root / "files" / relative
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup)
            entry["backup_path"] = str(backup.relative_to(PROJECT_ROOT))
            entry["backup_sha256"] = _sha256(backup)
            if entry["backup_sha256"] != entry["sha256_before"]:
                raise RuntimeError(f"backup hash mismatch: {target}")
        entries.append(entry)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "verified_before_migration",
        "policy_before": "historical_mixed_or_policy_A",
        "policy_after_requested": POLICY_B,
        "target_scene_ids": list(range(1, 39)),
        "excluded_scene_ids": list(range(39, 51)),
        "target_condition_scene_count": 76,
        "target_path_count": len(entries),
        "backed_up_existing_file_count": sum(item["existed_before"] for item in entries),
        "absent_target_count": sum(not item["existed_before"] for item in entries),
        "entries": entries,
        "protected_source_sha256_before": protected_source_hashes(),
        "protected_gt_roc_sha256_before": protected_gt_and_roc_hashes(),
        "code_and_settings_sha256": code_hashes(),
        "settings": {
            "held_book_occlusion_policy": POLICY_B,
            "held_book_occlusion_width_px": recognition.HELD_BOOK_LEFT_OCCLUSION_WIDTH_PX,
            "final_selection_min_height_px": recognition.FINAL_SELECTION_MIN_HEIGHT_PX,
            "minimum_storage_space_width_px": recognition.MIN_STORAGE_SPACE_WIDTH_PX,
            "book_width_mm": TEST_BOOK_WIDTH_MM,
            "geometry": storage_geometry_run_kwargs(),
        },
    }
    _write_json(backup_root / "manifest.json", manifest)
    return backup_root, manifest


def restore_backup(manifest: dict[str, Any]) -> None:
    for entry in reversed(manifest["entries"]):
        target = PROJECT_ROOT / entry["path"]
        if entry["existed_before"]:
            backup = PROJECT_ROOT / entry["backup_path"]
            if _sha256(backup) != entry["backup_sha256"]:
                raise RuntimeError(f"rollback backup damaged: {backup}")
            _atomic_copy(backup, target)
            if _sha256(target) != entry["sha256_before"]:
                raise RuntimeError(f"rollback target mismatch: {target}")
        elif target.exists():
            target.unlink()


def _saved_pose(
    prior: dict[str, Any],
    view: str,
) -> tuple[list[float] | None, str]:
    for item in prior.get("views", []):
        if item.get("view_id") == view and item.get("capture_tcp_pose") is not None:
            return [float(value) for value in item["capture_tcp_pose"]], "saved_scene_metadata"
    if prior.get("selected_view") == view and prior.get("selected_capture_tcp_pose") is not None:
        return [float(value) for value in prior["selected_capture_tcp_pose"]], "saved_selected_capture_pose"
    return None, "not_recoverable_from_saved_artifacts"


def _placeholder_pose(pose: list[float] | None) -> list[float]:
    # Planner uses only pose presence in `usable`; geometry and ranking do not
    # consume these values.  This placeholder is never persisted as a pose.
    return pose if pose is not None else [0.0] * 6


def _failure_candidate(view: str, message: str) -> StorageCaptureCandidate:
    return StorageCaptureCandidate(
        label=view,
        capture_index=int(view[-1]),
        recognition_error=message,
    )


def _candidate_record(
    candidate: StorageCaptureCandidate,
    pose: list[float] | None,
    pose_source: str,
    shot_relative: str,
) -> dict[str, Any]:
    decision = candidate.decision
    metadata = candidate.result[2] if candidate.result is not None else {}
    return {
        "view_id": candidate.label,
        "capture_index": candidate.capture_index,
        "capture_tcp_pose": pose,
        "capture_tcp_pose_source": pose_source,
        "shot_dir": shot_relative,
        "recognition_error": candidate.recognition_error or "",
        "policy_B_migration_evaluated": True,
        "candidate": {
            "label": candidate.label,
            "capture_index": candidate.capture_index,
            "usable": candidate.usable,
            "failure_reason": None if candidate.usable else candidate.failure_reason,
            "classification": decision.classification if decision else None,
            "physical_bottleneck_mm": candidate.physical_bottleneck_mm,
            "selected_space_width_info": candidate.selected_space_width_info,
            "selected_space_id": metadata.get("selected_space_id"),
            "upper_reach_valid": metadata.get("storage_space_upper_reach_valid"),
            "plan_feasible": candidate.plan_feasible,
        },
    }


def _replace_prefix(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, dict):
        return {key: _replace_prefix(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_prefix(item, old, new) for item in value]
    return value


def _rewrite_staged_json_paths(stage_shot: Path, official_shot: Path) -> None:
    old = str(stage_shot.resolve())
    new = str(official_shot.resolve())
    for path in stage_shot.glob("*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        _write_json(path, _replace_prefix(value, old, new))


def stage_view(
    *,
    condition: str,
    view: str,
    official_shot: Path,
    stage_shot: Path,
    prior_scene_metadata: dict[str, Any],
) -> tuple[StorageCaptureCandidate, dict[str, Any]]:
    stage_shot.mkdir(parents=True, exist_ok=True)
    rgb = np.load(official_shot / "input_rgb.npy", allow_pickle=False)
    depth = np.load(official_shot / "depth_u16_raw.npy", allow_pickle=False)
    camera = _read_json(official_shot / "camera_intrinsics.json")
    intr = storage_sam3.intrinsics_from_camera_params(camera)
    spine = recognition.load_npz(official_shot / "book_spine_masks.npz")
    ends = recognition.load_npz(official_shot / "book_end_masks.npz")
    effects = condition == "with_HeldBook"
    pose, pose_source = _saved_pose(prior_scene_metadata, view)
    try:
        result_2d, _, _, inference = storage_sam3.recognize_storage_space(
            rgb,
            depth_u16=depth,
            intr=intr,
            depth_scale=float(camera["depth_scale"]),
            spine_instances=spine,
            end_instances=ends,
            output_dir=stage_shot,
            held_book_effects_for_space_candidates=effects,
            held_book_effects_for_ransac=effects,
            held_book_occlusion_policy=POLICY_B,
        )
    except Exception as exc:
        candidate = _failure_candidate(view, f"{type(exc).__name__}: {exc}")
        _rewrite_staged_json_paths(stage_shot, official_shot)
        return candidate, _candidate_record(
            candidate,
            pose,
            pose_source,
            str(official_shot.parent.name + "/" + official_shot.name),
        )
    try:
        result = storage_sam3.run_from_rgbd(
            rgb,
            depth,
            intr,
            float(camera["depth_scale"]),
            shot_dir=stage_shot,
            spine_instances=spine,
            end_instances=ends,
            precomputed_recognition=result_2d,
            precomputed_inference_metadata=inference,
            **storage_geometry_run_kwargs(),
        )
        candidate = evaluate_storage_capture_candidate(
            label=view,
            capture_index=int(view[-1]),
            result=result,
            capture_tcp_pose=_placeholder_pose(pose),
            book_width_mm=TEST_BOOK_WIDTH_MM,
        )
    except Exception as exc:
        candidate = _failure_candidate(view, f"{type(exc).__name__}: {exc}")
    record = _candidate_record(
        candidate,
        pose,
        pose_source,
        str(official_shot.parent.name + "/" + official_shot.name),
    )
    return candidate, record


def _select_normal(
    candidates: dict[str, StorageCaptureCandidate],
) -> tuple[StorageCaptureCandidate, str, bool]:
    first_two = [candidates["view1"], candidates["view2"]]
    try:
        selected, reason = select_best_storage_capture(first_two)
        return selected, reason, False
    except RuntimeError:
        view3 = candidates.get("view3")
        if view3 is None:
            raise
        selected, reason = select_best_storage_capture(first_two + [view3])
        return selected, reason, True


def _save_stage_scene_rgb(path: Path, rgb: np.ndarray) -> None:
    _atomic_rgb(path, rgb)


def _policy_metadata(
    *,
    condition: str,
    scene_id: int,
    selected: StorageCaptureCandidate,
    selected_shot: Path,
    pose: list[float] | None,
    pose_source: str,
    code_sha: dict[str, str],
) -> dict[str, Any]:
    return {
        "scene_id": scene_id,
        "condition": condition,
        "policy": POLICY_B,
        "migration_generated_at": datetime.now().astimezone().isoformat(),
        "selected_view": selected.label,
        "selected_space_id": selected.result[2].get("selected_space_id") if selected.result else None,
        "source_shot_dir": str(selected_shot.parent.name + "/" + selected_shot.name),
        "selected_capture_tcp_pose": pose,
        "selected_capture_tcp_pose_source": pose_source,
        "capture_pose_available_for_coordinate_transform": pose is not None,
        "coordinate_transform_executed": False,
        "saved_rgbd_reused": True,
        "saved_sam3_masks_reused": True,
        "sam3_model_inference_executed": False,
        "hardware_executed": False,
        "held_book_occlusion_width_px": recognition.HELD_BOOK_LEFT_OCCLUSION_WIDTH_PX,
        "code_and_settings_sha256": code_sha,
    }


def stage_scene(
    *,
    condition: str,
    scene_id: int,
    scene: Path,
    stage_root: Path,
    code_sha: dict[str, str],
) -> dict[str, Any]:
    prior_path = scene / "scene_metadata.json"
    prior = _read_json(prior_path) if prior_path.is_file() else {}
    staged_scene = stage_root / scene.relative_to(PROJECT_ROOT)
    candidates: dict[str, StorageCaptureCandidate] = {}
    view_records: dict[str, dict[str, Any]] = {}
    official_shots: dict[str, Path] = {}
    staged_shots: dict[str, Path] = {}
    for view in VIEWS:
        shot = _shot_dir(scene, view)
        if shot is None:
            continue
        staged_shot = stage_root / shot.relative_to(PROJECT_ROOT)
        candidate, record = stage_view(
            condition=condition,
            view=view,
            official_shot=shot,
            stage_shot=staged_shot,
            prior_scene_metadata=prior,
        )
        candidates[view] = candidate
        view_records[view] = record
        official_shots[view] = shot
        staged_shots[view] = staged_shot
    if "view1" not in candidates or "view2" not in candidates:
        raise RuntimeError(f"view1/view2 missing: {condition} scene {scene_id}")
    selected, selection_reason, view3_used = _select_normal(candidates)
    if selected.result is None or selected.decision is None:
        raise RuntimeError(f"selected candidate has no result: {condition} scene {scene_id}")
    selected_stage_shot = staged_shots[selected.label]
    selected_official_shot = official_shots[selected.label]
    _, corrected_metadata = storage_sam3.apply_selected_triangular_space_mask_correction(
        selected.result[2],
        selected.result[1],
        space_type=selected.decision.classification,
    )
    pose, pose_source = _saved_pose(prior, selected.label)
    selected_rgb = np.load(selected_official_shot / "input_rgb.npy", allow_pickle=False)
    staged_scene.mkdir(parents=True, exist_ok=True)
    _save_stage_scene_rgb(staged_scene / "selected_rgb.png", selected_rgb)
    _atomic_copy(
        selected_stage_shot / "final_space_overlay.png",
        staged_scene / "selected_final_space_overlay.png",
    )
    aggregate = (
        stage_root
        / (STORAGE_ROOT / condition / "RGB" / f"{scene_id:04d}.png").relative_to(PROJECT_ROOT)
    )
    _save_stage_scene_rgb(aggregate, selected_rgb)
    prefix = "w" if condition == "with_HeldBook" else "wo"
    cvat_rgb = stage_root / (STORAGE_ROOT / "cvat" / f"{prefix}{scene_id:04d}.png").relative_to(PROJECT_ROOT)
    cvat_overlay = stage_root / (
        STORAGE_ROOT / "cvat" / "final_space_overlay" / f"{prefix}{scene_id:04d}.png"
    ).relative_to(PROJECT_ROOT)
    _save_stage_scene_rgb(cvat_rgb, selected_rgb)
    _atomic_copy(selected_stage_shot / "final_space_overlay.png", cvat_overlay)
    policy_metadata = _policy_metadata(
        condition=condition,
        scene_id=scene_id,
        selected=selected,
        selected_shot=selected_official_shot,
        pose=pose,
        pose_source=pose_source,
        code_sha=code_sha,
    )
    _write_json(staged_scene / "scene_metadata_policy_B.json", policy_metadata)
    scene_metadata = deepcopy(prior)
    scene_metadata.update(
        {
            "scene_id": scene_id,
            "condition": condition,
            "storage_source_module": "Strage_by_Detection1006",
            "storage_target_3d_mode": corrected_metadata.get("target_3d_mode"),
            "selected_view": selected.label,
            "selected_space_id": corrected_metadata.get("selected_space_id"),
            "selection_reason": selection_reason,
            "selected_capture_tcp_pose": pose,
            "coordinate_transform_capture_tcp_pose": pose,
            "coordinate_transform_tcp_pose_source": pose_source,
            "capture_pose_available_for_coordinate_transform": pose is not None,
            "coordinate_transform_executed": False,
            "selected_shot_dir": str(
                selected_official_shot.relative_to(scene)
            ),
            "selected_rgb": "selected_rgb.png",
            "aggregate_rgb": f"RGB/{scene_id:04d}.png",
            "selected_final_space_overlay": "selected_final_space_overlay.png",
            "view3_used": view3_used,
            "held_book_application_policy": corrected_metadata.get(
                "held_book_application_policy"
            ),
            "views": [view_records[view] for view in VIEWS if view in view_records],
            "policy_B_migration": policy_metadata,
            "insertion_executed": False,
            "spacer_motion_executed": False,
            "shelf_release_executed": False,
        }
    )
    if pose is None:
        scene_metadata["capture_pose_reconstruction_note"] = (
            "capture-time TCP pose is not present in saved artifacts and was not inferred"
        )
    _write_json(staged_scene / "scene_metadata.json", scene_metadata)
    for view, staged_shot in staged_shots.items():
        _rewrite_staged_json_paths(staged_shot, official_shots[view])
        for name in PROTECTED_VIEW_FILES:
            staged_copy = staged_shot / name
            if staged_copy.exists():
                staged_copy.unlink()
    return {
        "scene_id": scene_id,
        "condition": condition,
        "status": "success",
        "selected_view": selected.label,
        "selection_reason": selection_reason,
        "view3_used": view3_used,
        "selected_pose_available": pose is not None,
        "view_count": len(candidates),
        "usable_views": [view for view, candidate in candidates.items() if candidate.usable],
    }


def stage_all(stage_root: Path, report_root: Path) -> list[dict[str, Any]]:
    code_sha = code_hashes()
    rows: list[dict[str, Any]] = []
    for index, (condition, scene_id, scene) in enumerate(_scenes(), start=1):
        print(f"[STAGE {index}/76] {condition} scene_{scene_id:04d}", flush=True)
        rows.append(
            stage_scene(
                condition=condition,
                scene_id=scene_id,
                scene=scene,
                stage_root=stage_root,
                code_sha=code_sha,
            )
        )
    _write_csv(report_root / "scene_migration_results.csv", rows)
    return rows


def _stage_target(stage_root: Path, target: Path) -> Path:
    return stage_root / target.relative_to(PROJECT_ROOT)


def validate_stage(stage_root: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != 76 or any(row["status"] != "success" for row in rows):
        raise RuntimeError("not all 76 condition-scenes staged successfully")
    selected_rgb_count: dict[str, int] = {}
    for condition in CONDITIONS:
        selected_rgb_count[condition] = 0
        for scene_id in range(1, 39):
            scene = STORAGE_ROOT / condition / f"scene_{scene_id:04d}"
            staged_scene = _stage_target(stage_root, scene)
            metadata = _read_json(staged_scene / "scene_metadata.json")
            if metadata.get("policy_B_migration", {}).get("policy") != POLICY_B:
                raise RuntimeError(f"scene policy mismatch: {scene}")
            selected_shot = scene / str(metadata["selected_shot_dir"])
            staged_shot = _stage_target(stage_root, selected_shot)
            source_rgb = np.load(selected_shot / "input_rgb.npy", allow_pickle=False)
            for path in (
                staged_scene / "selected_rgb.png",
                _stage_target(
                    stage_root,
                    STORAGE_ROOT / condition / "RGB" / f"{scene_id:04d}.png",
                ),
            ):
                with Image.open(path) as opened:
                    actual = np.asarray(opened.convert("RGB"), dtype=np.uint8)
                if actual.shape != source_rgb.shape or not np.array_equal(actual, source_rgb):
                    raise RuntimeError(f"staged RGB mismatch: {path}")
            if _sha256(staged_scene / "selected_final_space_overlay.png") != _sha256(
                staged_shot / "final_space_overlay.png"
            ):
                raise RuntimeError(f"staged overlay mismatch: {scene}")
            selected_rgb_count[condition] += 1
            for view in VIEWS:
                shot = _shot_dir(scene, view)
                if shot is None:
                    continue
                stage_shot = _stage_target(stage_root, shot)
                metadata_path = stage_shot / "storage_recognition_metadata.json"
                if not metadata_path.is_file() or not (stage_shot / "storage_masks.npz").is_file():
                    raise RuntimeError(f"staged recognition outputs missing: {shot}")
                storage_metadata = _read_json(metadata_path)
                policy = (
                    storage_metadata.get("inference_metadata", {})
                    .get("held_book_application_policy", {})
                    .get("held_book_occlusion_policy")
                )
                if policy != POLICY_B:
                    raise RuntimeError(f"view policy mismatch: {shot}: {policy}")
    return {
        "condition_scene_count": len(rows),
        "selected_rgb_count": selected_rgb_count,
        "all_view_metadata_policy_B": True,
        "all_selected_rgb_pixel_exact": True,
        "all_selected_overlays_match_selected_view": True,
    }


def publish_stage(
    stage_root: Path,
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    updates: list[dict[str, Any]] = []
    for entry in manifest["entries"]:
        target = PROJECT_ROOT / entry["path"]
        staged = _stage_target(stage_root, target)
        if staged.is_file():
            before = _sha256(target) if target.is_file() else None
            after = _sha256(staged)
            if before == after:
                action = "unchanged"
            else:
                _atomic_copy(staged, target)
                action = "updated" if before is not None else "created"
            updates.append(
                {
                    "path": entry["path"],
                    "action": action,
                    "sha256_before": before,
                    "sha256_after": after,
                }
            )
        elif target.is_file():
            target.unlink()
            updates.append(
                {
                    "path": entry["path"],
                    "action": "removed_obsolete_policy_A_artifact",
                    "sha256_before": entry["sha256_before"],
                    "sha256_after": None,
                }
            )
        else:
            updates.append(
                {
                    "path": entry["path"],
                    "action": "absent",
                    "sha256_before": None,
                    "sha256_after": None,
                }
            )
    return updates


def _status_output() -> str:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "detection.pro_handbook.thesis.storage_recognition_collection",
            "--status",
        ],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def validate_published(
    source_before: dict[str, str],
    gt_roc_before: dict[str, str],
) -> dict[str, Any]:
    source_after = protected_source_hashes()
    gt_roc_after = protected_gt_and_roc_hashes()
    if source_before != source_after:
        raise RuntimeError("protected RGB-D or SAM3 source hashes changed")
    if gt_roc_before != gt_roc_after:
        raise RuntimeError("GT/IoU/ROC protected hashes changed")
    policy_mismatches: list[str] = []
    pixel_mismatches: list[str] = []
    overlay_mismatches: list[str] = []
    for condition, scene_id, scene in _scenes():
        scene_metadata = _read_json(scene / "scene_metadata.json")
        if scene_metadata.get("policy_B_migration", {}).get("policy") != POLICY_B:
            policy_mismatches.append(str(scene.relative_to(PROJECT_ROOT)))
        selected_shot = scene / str(scene_metadata["selected_shot_dir"])
        source_rgb = np.load(selected_shot / "input_rgb.npy", allow_pickle=False)
        for path in (
            scene / "selected_rgb.png",
            STORAGE_ROOT / condition / "RGB" / f"{scene_id:04d}.png",
        ):
            with Image.open(path) as opened:
                actual = np.asarray(opened.convert("RGB"), dtype=np.uint8)
            if actual.shape != source_rgb.shape or not np.array_equal(actual, source_rgb):
                pixel_mismatches.append(str(path.relative_to(PROJECT_ROOT)))
        if _sha256(scene / "selected_final_space_overlay.png") != _sha256(
            selected_shot / "final_space_overlay.png"
        ):
            overlay_mismatches.append(str(scene.relative_to(PROJECT_ROOT)))
        for view in VIEWS:
            shot = _shot_dir(scene, view)
            if shot is None:
                continue
            metadata = _read_json(shot / "storage_recognition_metadata.json")
            policy = (
                metadata.get("inference_metadata", {})
                .get("held_book_application_policy", {})
                .get("held_book_occlusion_policy")
            )
            if policy != POLICY_B:
                policy_mismatches.append(str(shot.relative_to(PROJECT_ROOT)))
    status = _status_output()
    if "With completed scenes: 38" not in status or "Completed pairs: 38" not in status:
        raise RuntimeError("collection status did not reach 38 completed pairs\n" + status)
    if policy_mismatches or pixel_mismatches or overlay_mismatches:
        raise RuntimeError(
            "published validation mismatch: "
            f"policy={policy_mismatches}, pixel={pixel_mismatches}, "
            f"overlay={overlay_mismatches}"
        )
    return {
        "status_output": status,
        "protected_source_file_count": len(source_after),
        "protected_source_hashes_unchanged": True,
        "protected_gt_roc_file_count": len(gt_roc_after),
        "protected_gt_roc_hashes_unchanged": True,
        "all_156_shots_policy_B": True,
        "all_76_selected_rgb_pixel_exact": True,
        "all_76_scene_and_cvat_outputs_consistent": True,
        "scene_0039_to_0050_created": False,
        "hardware_executed": False,
        "sam3_model_inference_executed": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="required to back up, stage, and publish the complete migration",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.apply:
        raise SystemExit("Refusing to migrate without explicit --apply")
    if recognition.DEFAULT_HELD_BOOK_OCCLUSION_POLICY != POLICY_B:
        raise RuntimeError("Storage recognition default is not policy B")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_root = REPORT_PARENT / f"policy_B_complete_migration_{stamp}"
    report_root.mkdir(parents=True, exist_ok=False)
    backup_root, manifest = create_verified_backup(stamp)
    source_before = dict(manifest["protected_source_sha256_before"])
    gt_roc_before = dict(manifest["protected_gt_roc_sha256_before"])
    _write_json(
        report_root / "migration_state.json",
        {
            "status": "backup_verified_before_staging",
            "backup_root": str(backup_root.relative_to(PROJECT_ROOT)),
        },
    )
    published = False
    try:
        with tempfile.TemporaryDirectory(prefix="storage-policy-B-migration-") as temporary:
            stage_root = Path(temporary)
            rows = stage_all(stage_root, report_root)
            stage_validation = validate_stage(stage_root, rows)
            _write_json(report_root / "stage_validation.json", stage_validation)
            updates = publish_stage(stage_root, manifest)
            published = True
            _write_csv(report_root / "updated_files.csv", updates)
        final_validation = validate_published(source_before, gt_roc_before)
        _write_json(report_root / "final_validation.json", final_validation)
        manifest["status"] = "migration_applied_and_verified"
        manifest["report_root"] = str(report_root.relative_to(PROJECT_ROOT))
        manifest["updated_file_count"] = sum(
            item["action"] in {"updated", "created", "removed_obsolete_policy_A_artifact"}
            for item in updates
        )
        manifest["unchanged_target_count"] = sum(
            item["action"] == "unchanged" for item in updates
        )
        _write_json(backup_root / "manifest.json", manifest)
        _write_json(
            report_root / "migration_state.json",
            {
                "status": "complete",
                "backup_root": str(backup_root.relative_to(PROJECT_ROOT)),
                "updated_file_count": manifest["updated_file_count"],
                "unchanged_target_count": manifest["unchanged_target_count"],
            },
        )
    except Exception as exc:
        if published:
            restore_backup(manifest)
        manifest["status"] = (
            "rolled_back_after_failure" if published else "staging_failed_official_data_unchanged"
        )
        manifest["failure"] = f"{type(exc).__name__}: {exc}"
        _write_json(backup_root / "manifest.json", manifest)
        _write_json(
            report_root / "migration_state.json",
            {
                "status": manifest["status"],
                "failure": manifest["failure"],
                "backup_root": str(backup_root.relative_to(PROJECT_ROOT)),
            },
        )
        raise
    print(
        "Migration complete: "
        f"backup={backup_root}, report={report_root}, "
        f"updated={manifest['updated_file_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

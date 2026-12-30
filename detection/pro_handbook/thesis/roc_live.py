"""Explicitly enabled bridges from ROC trials to existing live entry points."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from detection.pro_handbook.thesis import roc_experiment as roc


ENV_TASK = "BOOK_ROC_TASK"
ENV_TRIAL_ID = "BOOK_ROC_TRIAL_ID"
ENV_ACTIVE_DIR = "BOOK_ROC_ACTIVE_TRIAL_DIR"
ENV_MAX_ATTEMPTS = "BOOK_ROC_MAX_ATTEMPTS"
ENV_SEVERITY_CONFIG = "BOOK_ROC_SEVERITY_CONFIG"
ENV_COMPLETED = "BOOK_ROC_COMPLETED"


def active(task: str | None = None) -> bool:
    configured = os.environ.get(ENV_TASK, "").strip()
    return bool(configured) and (task is None or configured == task)


def completed() -> bool:
    return os.environ.get(ENV_COMPLETED, "") == "1"


def storage_condition() -> str | None:
    """Return the active storage ROC condition without initializing hardware."""
    if not active("storage"):
        return None
    condition = _row("storage")["storage_condition"]
    if condition not in {"with_held_book", "without_held_book"}:
        raise RuntimeError(f"unknown storage ROC condition: {condition!r}")
    return condition


def storage_non_grasp_active() -> bool:
    return storage_condition() == "without_held_book"


def storage_book_width_mm() -> float:
    """Return the required per-trial master width; never fall back to 15 mm."""
    row = _row("storage")
    try:
        width = float(row["book_width_mm"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "active storage ROC trial has no valid explicit book_width_mm"
        ) from exc
    if not np.isfinite(width) or width <= 0.0:
        raise RuntimeError(f"invalid active storage ROC book_width_mm: {width}")
    return width


def _row(task: str) -> dict[str, str]:
    if not active(task):
        raise RuntimeError(f"ROC live context is not active for {task}")
    raw = os.environ.get(ENV_TRIAL_ID, "").strip()
    if not raw:
        raise RuntimeError(f"{ENV_TRIAL_ID} is missing")
    return roc.resolve_trial(task, int(raw), resume=False)


def _severity() -> dict[str, Any] | None:
    raw = os.environ.get(ENV_SEVERITY_CONFIG, "").strip()
    return None if not raw else json.loads(Path(raw).read_text(encoding="utf-8"))


def _prepare(
    task: str, rgb_bgr: np.ndarray, depth: np.ndarray,
    *, original_prediction: Path | None = None,
) -> tuple[np.ndarray, dict[str, str], Path]:
    row = _row(task)
    canonical_directory = roc.trial_dir(row)
    if canonical_directory.exists():
        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        directory = canonical_directory / "retry_attempts" / stamp
    else:
        directory = canonical_directory
    points = roc.annotate_polygon_8(rgb_bgr, title=f"ROC {task} trial {row['trial_id']}")
    gt = roc.polygon_mask(rgb_bgr.shape[:2], points)
    generated = roc.generate_for_bin(
        gt, row["error_type"], int(row["target_iou_bin"]), int(row["random_seed"]),
        severity_ranges=_severity(),
        max_attempts=int(os.environ.get(ENV_MAX_ATTEMPTS, "5000")),
    )
    # Recompute the recorded score from the two ROC masks themselves.  No
    # natural SAM3 mask participates in the trial IoU definition.
    actual_iou = roc.mask_iou(gt, generated.mask)
    paths = roc.save_mask_artifacts(directory, rgb_bgr, gt, generated.mask, points, generated)
    depth_path = directory / "input_depth.npy"
    np.save(depth_path, np.asarray(depth), allow_pickle=False)
    paths["depth_path"] = str(depth_path)
    original_path = ""
    if original_prediction is not None and original_prediction.is_file():
        destination = directory / "original_prediction_mask.png"
        shutil.copy2(original_prediction, destination)
        original_path = str(destination)
    metadata = {
        **row, **paths, "actual_iou": actual_iou,
        "actual_iou_definition": "iou(gt_mask, artificial_mask)",
        "error_parameters": generated.parameters, "gt_polygon_points": points,
        "original_prediction_mask_path": original_path,
        "original_prediction_status": (
            "available" if original_path else "not_run"
        ),
        "calculated_grasp_position": None, "calculated_storage_position": None,
        "success": "", "task_success": None,
        "timestamp": roc.now_iso(), "dry_run": False,
        "robot_motion_executed": False, "candidate_attempts": generated.attempts,
        "task_result_recorded": False,
        "downstream_result_path": "",
    }
    metadata_path = directory / "trial_metadata.json"
    metadata["trial_metadata_path"] = str(metadata_path)
    roc.write_json_atomic(metadata_path, metadata)
    os.environ[ENV_ACTIVE_DIR] = str(directory)
    return generated.mask, row, directory


def prepare_retrieval_override(shot_dir: str | Path) -> np.ndarray:
    shot = Path(shot_dir)
    rgb = cv2.imread(str(shot / "after_init_rgb.png"), cv2.IMREAD_COLOR)
    depth = np.load(shot / "after_init_depth.npy", allow_pickle=False)
    if rgb is None:
        raise FileNotFoundError(shot / "after_init_rgb.png")
    mask, _, _ = _prepare("retrieval", rgb, depth)
    return mask


def prepare_storage_override(
    selected_candidate: Any,
    *, evaluate_candidate: Callable[..., Any],
) -> Any:
    """Reject the retired normal-0911 ROC bridge before it can run inference."""
    del selected_candidate, evaluate_candidate
    raise RuntimeError(
        "the legacy Storage_by_Detection0911 ROC bridge is disabled; "
        "use Storage_integration_ROC.py for spine-plane-only single-view storage ROC"
    )


def prepare_storage_single_view_artificial_mask(
    rgb_bgr: np.ndarray,
    depth_raw: np.ndarray,
) -> tuple[np.ndarray, Path]:
    """Create GT/artificial mask immediately after the one ROC RGB-D capture."""
    artificial, _, directory = _prepare("storage", rgb_bgr, depth_raw)
    return artificial, directory


def record_storage_single_view_geometry(
    *,
    directory: Path,
    shot_dir: Path,
    capture_tcp_pose: tuple[float, ...],
    geometry_metadata: dict[str, Any],
) -> None:
    """Record frozen artificial segmentation and spine-plane provenance."""
    del directory
    _update_metadata(
        downstream_result_path=str(shot_dir / "geometry_metadata.json"),
        original_prediction_mask_path="",
        original_prediction_status="not_run",
        segmentation_source="artificial_mask",
        iou_definition="gt_vs_artificial",
        depth_plane_source="sam3_non_held_book_spine_masks",
        sam3_status="book_spine_only",
        sam3_start_count=int(
            bool(geometry_metadata.get("sam3_service_started_by_trial", False))
        ),
        sam3_inference_count=1,
        sam3_book_spine_inference=True,
        sam3_book_spine_inference_count=1,
        sam3_book_end_inference=False,
        sam3_book_end_inference_count=0,
        ocr_executed=False,
        ocr_count=0,
        storage_capture_mode="single_view",
        storage_capture_view="View1",
        storage_capture_count=1,
        capture_tcp_pose=list(capture_tcp_pose),
        target_source="artificial_mask",
        target_pixel_source="artificial_mask",
        target_depth_source="ransac_plane",
        physical_width_source="artificial_mask_plus_ransac_plane",
        natural_selected_space_used=False,
        natural_classification_used=False,
        upper_reach_check="not_run",
        upper_reach_legacy_neighbor_bottom_check="not_run",
        upper_reach_sam3_dependency=False,
        artificial_target_height_check=geometry_metadata.get(
            "artificial_target_height_check"
        ),
        held_book_spine_indices=geometry_metadata.get(
            "held_book_spine_indices", []
        ),
        recognition_frozen_before_book_setup=True,
    )


def _metadata_path() -> Path:
    raw = os.environ.get(ENV_ACTIVE_DIR, "").strip()
    if not raw:
        raise RuntimeError("ROC active trial directory is unavailable")
    return Path(raw) / "trial_metadata.json"


def _update_metadata(**updates: Any) -> dict[str, Any]:
    path = _metadata_path()
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(updates)
    roc.write_json_atomic(path, data)
    return data


def _merge_diagnostic_values(
    current: dict[str, Any],
    updates: dict[str, Any],
) -> dict[str, Any]:
    merged = dict(current)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_diagnostic_values(merged[key], value)
        else:
            merged[key] = value
    return merged


def record_retrieval_position_diagnostics(updates: dict[str, Any]) -> None:
    """Persist and print observation-only retrieval position diagnostics."""
    if not active("retrieval"):
        return
    metadata_path = _metadata_path()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    current = metadata.get("position_diagnostics")
    if not isinstance(current, dict):
        current = {}
    merged = _merge_diagnostic_values(current, roc.json_safe(updates))
    output_path = metadata_path.parent / "position_diagnostics.json"
    roc.write_json_atomic(output_path, merged)
    _update_metadata(
        position_diagnostics=merged,
        position_diagnostics_path=str(output_path),
    )
    print("\n[ROC POSITION DIAGNOSTICS]\n")
    print(json.dumps(merged, ensure_ascii=False, indent=2, allow_nan=False))


def _open_review(directory: Path) -> None:
    names = ["input_rgb.png", "gt_overlay.png", "artificial_mask_overlay.png",
             "gt_artificial_comparison_overlay.png"]
    images = [cv2.imread(str(directory / name), cv2.IMREAD_COLOR) for name in names]
    if any(image is None for image in images):
        return
    height, width = images[0].shape[:2]
    resized = [cv2.resize(image, (width // 2, height // 2)) for image in images]
    review = np.vstack((np.hstack(resized[:2]), np.hstack(resized[2:])))
    review_path = directory / "pre_motion_review.png"
    cv2.imwrite(str(review_path), review)
    try:
        subprocess.Popen(["xdg-open", str(review_path)], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        print(f"[ROC] review viewer could not be opened: {exc}")


def confirm_pre_motion(
    task: str, *, calculated_grasp_position: Any = None,
    calculated_storage_position: Any = None, validity: Any = None,
    prompt_for_motion: bool = True,
) -> None:
    if not active(task):
        return
    data = _update_metadata(
        calculated_grasp_position=calculated_grasp_position,
        calculated_storage_position=calculated_storage_position,
        downstream_validity=validity,
    )
    directory = Path(os.environ[ENV_ACTIVE_DIR])
    original_source = None
    if task == "retrieval":
        # The current retrieval recognizer writes this after GT annotation.
        # Find it from its recorded returned shot directory when available.
        shot = data.get("recognition_shot_dir")
        if shot:
            original_source = Path(shot) / "original_prediction_mask.png"
    if original_source is not None and original_source.is_file():
        destination = directory / "original_prediction_mask.png"
        if not destination.exists():
            shutil.copy2(original_source, destination)
        _update_metadata(original_prediction_mask_path=str(destination))
    _open_review(directory)
    print("\n[ROC PRE-MOTION REVIEW]")
    for key in ("trial_id", "task", "book_id", "storage_condition",
                "target_iou_bin", "actual_iou", "error_type", "error_parameters"):
        print(f"{key}: {data.get(key)}")
    print(f"calculated_grasp_position: {calculated_grasp_position}")
    print(f"calculated_storage_position: {calculated_storage_position}")
    print(f"validity: {validity}")
    if not prompt_for_motion:
        return
    while True:
        answer = input("Proceed with robot motion? [y/n]: ").strip().lower()
        if answer in {"y", "yes"}:
            _update_metadata(robot_motion_confirmed=True)
            return
        if answer in {"n", "no"}:
            _update_metadata(robot_motion_confirmed=False)
            raise KeyboardInterrupt("ROC robot motion declined by operator")


def prepare_non_grasp_insertion_book(
    hand_worker: Any,
    *,
    input_fn: Callable[[str], str] | None = None,
) -> None:
    """Run the two-stage post-recognition setup for one non-grasp trial.

    The physical calls deliberately reuse the same synchronous open and grasp
    worker APIs used at the start of Strage_by_Detection1006.py.  No camera or
    recognition function is called from this transition.
    """
    if not storage_non_grasp_active():
        raise RuntimeError(
            "non-grasp insertion-book setup requires an active "
            "without_held_book storage ROC trial"
        )
    read_input = input if input_fn is None else input_fn

    print("\nNon-grasp image acquisition and target calculation completed.")
    hand_worker.open_until_full(asynchronous=False)
    _update_metadata(non_grasp_gripper_opened_after_recognition=True)

    read_input(
        "Place the insertion book in the gripper.\n"
        "Press Enter when the book is correctly positioned..."
    )
    hand_worker.grasp()
    _update_metadata(
        non_grasp_insertion_book_grasped=True,
        robot_motion_confirmed=True,
    )
    print("[ROC NON-GRASP] insertion book grasped; proceeding to storage motion")


def set_retrieval_result_context(shot_dir: str | Path) -> None:
    if active("retrieval"):
        shot = Path(shot_dir)
        directory = Path(os.environ[ENV_ACTIVE_DIR])
        copied: dict[str, str] = {}
        for source_name, destination_name in (
            ("offline_recognition_result.json", "downstream_result.json"),
            ("final.png", "downstream_result.png"),
            ("original_prediction_mask.png", "original_prediction_mask.png"),
            ("artificial_mask_used_for_depth.png", "artificial_mask_used_for_depth.png"),
        ):
            source = shot / source_name
            destination = directory / destination_name
            if source.is_file() and not destination.exists():
                shutil.copy2(source, destination)
                copied[source_name] = str(destination)
        _update_metadata(
            recognition_shot_dir=str(shot),
            downstream_result_path=copied.get(
                "offline_recognition_result.json", ""
            ),
            original_prediction_mask_path=copied.get(
                "original_prediction_mask.png", ""
            ),
        )


def mark_robot_motion_started(task: str) -> None:
    """Persist a conservative no-auto-retry marker immediately before motion."""
    if not active(task):
        return
    _update_metadata(
        robot_motion_executed=True,
        robot_motion_started_at=roc.now_iso(),
        task_result_recorded=False,
    )


def _record_manual_result(task: str, prompt: str) -> bool:
    while True:
        answer = input(prompt).strip().lower()
        if answer in {"y", "yes", "n", "no"}:
            success = answer in {"y", "yes"}
            break
    data = _update_metadata(
        success=success,
        task_success=success,
        completed=True,
        robot_motion_executed=True,
        task_result_recorded=True,
        completed_at=roc.now_iso(),
    )
    row = _row(task)
    roc.update_trial_records(task, row, data)
    os.environ[ENV_COMPLETED] = "1"
    os.environ.pop(ENV_TASK, None)
    os.environ.pop(ENV_TRIAL_ID, None)
    return success


def record_manual_success(task: str) -> bool:
    if not active(task):
        return False
    prompt = (
        "Retrieval completed successfully? [y/n]: "
        if task == "retrieval" else "Storage completed successfully? [y/n]: "
    )
    return _record_manual_result(task, prompt)


def record_retrieval_collision_progress(
    collision_metadata: dict[str, Any],
) -> None:
    """Persist collision recovery progress before the operator outcome prompt."""
    if not active("retrieval"):
        return
    _update_metadata(**collision_metadata)


def record_retrieval_collision_result(
    collision_metadata: dict[str, Any] | None,
) -> bool:
    """Record an expected J1 collision as a completed ROC task outcome."""
    if not active("retrieval"):
        return False
    if collision_metadata is None:
        raise ValueError("retrieval collision metadata is required")
    record_retrieval_collision_progress(collision_metadata)
    print(
        "\n[ROC RETRIEVAL COLLISION RESULT]\n\n"
        "Collision was detected during retrieval.\n"
        "Robot retreated safely.\n"
        "Gripper restored to grasp state.\n"
    )
    return _record_manual_result(
        "retrieval",
        "Was the retrieval task successful? [y/n]: ",
    )
